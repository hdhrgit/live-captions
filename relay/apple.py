"""Apple speech backend: English captions from macOS 26's on-device
SpeechAnalyzer (mac/apple-speech), streamed instead of chunked.

A channel with "asr": "apple" and English audio keeps one TCP connection
to the Apple speech server for the whole session and sends it the audio as
it arrives (16 kHz mono s16le). The server answers with JSON lines, one per
result, timed in seconds from the start of that connection's audio:

  POST /v1/stream?locale=en-US      (body: raw PCM until the client closes)
  -> 200, application/x-ndjson:
     {"final": true, "text": "...", "start": 1.20, "end": 3.48,
      "words": [["Hello", 1.20, 1.52], ...]}        (words when available)
     {"final": false, ...}                           (volatile, not shown)
     {"error": "..."}                                (then the server closes)
  GET /health -> {"ok": true, "backend": "apple", "api": 1, "sessions": N, ...}

Final results become cues as soon as they arrive, so the video needs only
a few seconds of delay (APPLE_DELAY) instead of the chunked path's 20.
"""
import bisect
import collections
import json
import logging
import os
import queue
import re
import socket
import threading
import time
import urllib.parse
import urllib.request

import numpy as np

log = logging.getLogger("apple")
SR = 16000
TICKS = 90000
APPLE_URL = os.environ.get("APPLE_URL", "")
LOCALE = os.environ.get("APPLE_LOCALE", "en-US")
# Seconds of 16 kHz audio the send queue holds while the server is slow;
# more is dropped (and the stream re-anchored).
SEND_BACKLOG = float(os.environ.get("APPLE_BACKLOG", "10"))
IO_TIMEOUT = 5.0
# .fastResults (APPLE_FAST=1, the default): finals 0.9 s after the speech
# instead of 2.9 s, text nearly the same (Mac mini M4, 8525 news).
FAST = os.environ.get("APPLE_FAST", "1") == "1"
# Translated streams: the Mac closes text left open this long (s), so a long
# sentence is translated and shown in pieces (Chinese news: 10-20 s sentences).
FINALIZE = float(os.environ.get("APPLE_FINALIZE", "5"))


def supports(h, lang):
    """(ok, why not) for captions in English from audio in lang (ISO code)
    on the server whose /health is h: English always; another language
    needs API 2, a recognizer for it and its translation to English
    downloaded on the Mac. Not while the server reports itself overloaded
    (most of its streams far behind; it refuses new ones with 503 then)."""
    if h.get("overloaded"):
        return False, (f"the Apple speech server is overloaded (streams over {h.get('overload_lag_s', 15):g} s "
                       f"behind, {h.get('sessions', '?')} sessions)")
    if lang == "en":
        return True, None
    if int(h.get("api") or 1) < 2:
        return False, "the Apple speech server is API 1 (English only): rebuild it"
    codes = list(h.get("speech") or []) + list(h.get("dictation") or [])
    if not any({"iw": "he"}.get(c.lower().split("-")[0], c.lower().split("-")[0]) == lang for c in codes):
        return False, f"no Apple recognizer for {lang}"
    t = (h.get("translation_to_en") or {}).get(lang)
    if t is not None and t != "installed":
        return False, f"translation {lang}->en {t} (System Settings > Language & Region > Translation Languages)"
    return True, None


def health(url, timeout=1.0):
    """The Apple speech server's /health, or None if it doesn't answer."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout) as r:
            h = json.load(r)
        return h if h.get("ok", True) and h.get("backend") == "apple" else None
    except Exception:  # noqa: BLE001 - down, refused or not an Apple server
        return None


class Timemap:
    """Seconds of the stream sent to the server -> source PTS (90 kHz ticks)
    and the wall time (time.monotonic()) the audio arrived. An anchor is set
    at the start and wherever the source's timestamps jump, so results stay
    on the picture across discontinuities. Written by the feeding thread,
    read by the result reader: guarded by its own lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.anchors = collections.deque(maxlen=4096)   # (sample, pts)
        self.walls = collections.deque(maxlen=4096)     # (sample, monotonic)

    def anchor(self, sample, pts):
        with self.lock:
            self.anchors.append((sample, pts))

    def arrived(self, sample, wall):
        with self.lock:
            self.walls.append((sample, wall))

    def pts(self, sec):
        n = sec * SR
        with self.lock:
            anchors = list(self.anchors)
        if not anchors:
            return None
        base = next(((s, p) for s, p in reversed(anchors) if s <= n), anchors[0])
        return int(base[1] + (n - base[0]) * TICKS / SR)

    def wall(self, sec):
        """When the audio at sec arrived (the first send covering it)."""
        n = sec * SR
        with self.lock:
            walls = list(self.walls)
        if not walls:
            return None
        i = bisect.bisect_left(walls, (n, float("-inf")))
        return walls[min(i, len(walls) - 1)][1]


def regions(words, gap=0.3):
    """Speech regions (start, end) in stream seconds from word timings."""
    out = []
    for _, a, b in words:
        if out and a - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(r) for r in out]


def drop_repeats(text):
    """A translation that loops ("the sense is less, the atmosphere is less,
    the sense is less, ...", seen on a cut-off fragment of an ad): each
    clause or sentence only once, and a trailing fragment of a repeat goes
    too."""
    parts = re.split(r"(?<=[,;.!?])\s+", text.strip())
    out, seen = [], set()
    for part in parts:
        norm = re.sub(r"\W+", " ", part.lower()).strip()
        if not norm or norm in seen or any(x.startswith(norm) for x in seen if len(norm) < len(x)):
            continue
        seen.add(norm)
        out.append(part)
    return " ".join(out).rstrip(",;")


def join_words(words):
    """Text from (word, start, end) tokens: spaces between words, none before
    punctuation tokens."""
    out = ""
    for w, _, _ in words:
        w = w.strip()
        if not w:
            continue
        out += w if not out or w[0] in ",.;:?!%)'" else " " + w
    return out


def skip_words(words, n):
    """words without their first n words (punctuation-only tokens don't
    count, and those right after the n-th go too)."""
    k, i = 0, 0
    while i < len(words) and k < n:
        if re.sub(r"\W", "", words[i][0]):
            k += 1
        i += 1
    while i < len(words) and not re.sub(r"\W", "", words[i][0]):
        i += 1
    return words[i:]


def piece_times(pieces, words):
    """(start, end) in stream seconds for each text piece, from the word
    timings, matched by character position (whitespace ignored, so it does
    not depend on how the recognizer splits tokens); None without words."""
    if not words:
        return None
    ends, c = [], 0
    for w, _, _ in words:
        c += len("".join(w.split()))
        ends.append(c)
    out, pos = [], 0
    for p in pieces:
        n = len("".join(p.split()))
        i = next((k for k, e in enumerate(ends) if e > pos), len(words) - 1)
        j = next((k for k, e in enumerate(ends) if e >= pos + n), len(words) - 1)
        out.append((words[i][1], words[max(i, j)][2]))
        pos += n
    return out


class Stream:
    """One channel's connection to the Apple speech server.

    feed() is called by the session's ASR thread for every piece of audio;
    it returns False while the server is not connected (the caller then
    uses its chunked backend). on_result(result, timemap, arrived_at) is
    called from the reader thread for every JSON line. Reconnects with
    backoff (1 s doubling to 30 s) until stop is set."""

    def __init__(self, url, on_result, stop, name="apple", lang="en"):
        """lang: the audio's language (ISO code); not English: translated to
        English on the Mac."""
        self.url, self.on_result, self.stop, self.name = url.rstrip("/"), on_result, stop, name
        # The Mac's equivalent-locale lookup for a bare "zh" is not sure to
        # land on Mandarin (it has zh-CN, zh-TW, zh-HK and yue-CN).
        self.locale = LOCALE if lang == "en" else {"zh": "zh-CN"}.get(lang, lang)
        self.translate = "" if lang == "en" else "en"
        self.lock = threading.Lock()
        self.connected = False
        self.sock = None
        self.gen = 0
        self.samples = 0          # samples sent on the current connection
        self.next_pts = None      # PTS of the next sample fed (kept across reconnects)
        self.reanchor = True
        self.timemap = Timemap()
        self.sendq = queue.Queue(maxsize=max(4, int(SEND_BACKLOG * 50)))   # ~20 ms pieces
        self.stats = {"state": "connecting", "connects": 0, "errors": 0, "dropped_s": 0.0,
                      "last_error": None}
        self.thread = threading.Thread(target=self.run, name=f"{name}-apple", daemon=True)

    def start(self):
        self.thread.start()
        return self

    # ---------------------------------------------------------- feeding ---

    def feed(self, start, samples):
        """Queue audio (float32 mono 16 kHz; start: its PTS or None if it
        follows the previous piece). False if not connected."""
        n = len(samples)
        now = time.monotonic()
        with self.lock:
            if start is not None:
                if self.next_pts is None or abs(start - self.next_pts) > TICKS // 5:
                    self.reanchor = True
                self.next_pts = start
            if not self.connected or self.next_pts is None:
                if self.next_pts is not None:
                    self.next_pts += n * TICKS // SR
                return False
            if self.reanchor:
                self.timemap.anchor(self.samples, self.next_pts)
                self.reanchor = False
            pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
            try:
                self.sendq.put_nowait((self.gen, pcm))
            except queue.Full:
                # The server isn't keeping up: drop, and re-anchor so the
                # timeline stays right for what follows.
                self.stats["dropped_s"] = round(self.stats["dropped_s"] + n / SR, 2)
                self.next_pts += n * TICKS // SR
                self.reanchor = True
                return True
            self.samples += n
            self.timemap.arrived(self.samples, now)
            self.next_pts += n * TICKS // SR
        return True

    # ------------------------------------------------------- connection ---

    def connect(self):
        """(socket, bytes already read past the response headers)."""
        u = urllib.parse.urlparse(self.url)
        sock = socket.create_connection((u.hostname, u.port or 80), timeout=5)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            path = (u.path.rstrip("/") or "") + (f"/v1/stream?locale={urllib.parse.quote(self.locale)}"
                                                 f"&fast={int(FAST)}"
                                                 + (f"&translate={self.translate}&finalize={FINALIZE:g}"
                                                    if self.translate else ""))
            sock.sendall((f"POST {path} HTTP/1.1\r\nHost: {u.netloc}\r\n"
                          "Content-Type: audio/L16;rate=16000;channels=1\r\n"
                          "Connection: close\r\n\r\n").encode())
            data = b""
            while b"\r\n\r\n" not in data:
                more = sock.recv(4096)
                if not more:
                    break
                data += more
                if len(data) > 65536:
                    break
            head, _, rest = data.partition(b"\r\n\r\n")
            status = head.split(b"\r\n", 1)[0].decode("latin-1").split()
            if len(status) < 2 or status[1] != "200":
                raise ConnectionError(f"server answered {' '.join(status[1:]) or 'nothing'}: "
                                      f"{rest.decode('utf-8', 'replace').strip()[:200]}")
        except BaseException:
            sock.close()
            raise
        # A read timing out is normal (no results in silence); a send that
        # can't go out for IO_TIMEOUT s means the server is gone.
        sock.settimeout(IO_TIMEOUT)
        return sock, rest

    def run(self):
        pause = 1.0
        while not self.stop.is_set():
            try:
                sock, rest = self.connect()
            except Exception as e:  # noqa: BLE001 - down: retry with backoff
                self.fail(f"connect: {type(e).__name__}: {e}")
                self.stop.wait(pause)
                pause = min(pause * 2, 30.0)
                continue
            with self.lock:
                self.gen += 1
                gen = self.gen
                self.samples = 0
                self.timemap = Timemap()
                self.reanchor = True
                while not self.sendq.empty():
                    with _suppress():
                        self.sendq.get_nowait()
                self.sock, self.connected = sock, True
            self.stats["state"] = "connected"
            self.stats["connects"] += 1
            log.info("%s: Apple speech connected (%s)", self.name, self.url)
            reader = threading.Thread(target=self.read, args=(sock, rest, gen), name=f"{self.name}-apple-read",
                                      daemon=True)
            reader.start()
            t_conn = time.monotonic()
            err = None
            try:
                while not self.stop.is_set() and reader.is_alive():
                    try:
                        g, pcm = self.sendq.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    if g == gen:
                        sock.sendall(pcm)
            except OSError as e:
                err = f"send: {e}"
            with self.lock:
                self.connected = False
                self.sock = None
            with _suppress():
                sock.shutdown(socket.SHUT_RDWR)
            sock.close()
            reader.join(2)
            if self.stop.is_set():
                break
            self.fail(err or self.stats.get("read_error") or "server closed the stream")
            if time.monotonic() - t_conn > 60:
                pause = 1.0   # it ran a while: reconnect at once-ish
            self.stop.wait(pause)
            pause = min(pause * 2, 30.0)
        self.stats["state"] = "stopped"

    def fail(self, why):
        if self.stats["state"] != f"down: {why}":
            log.warning("%s: Apple speech %s; chunked backend meanwhile", self.name, why)
        self.stats["state"] = f"down: {why}"
        self.stats["errors"] += 1
        self.stats["last_error"] = why

    def read(self, sock, buf, gen):
        self.stats["read_error"] = None
        try:
            while not self.stop.is_set():
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not self.handle(line, gen):
                        return
                try:
                    more = sock.recv(65536)
                except socket.timeout:
                    continue   # nothing to say (silence): keep listening
                if not more:
                    self.stats["read_error"] = "server closed the stream"
                    return
                buf += more
        except OSError as e:
            self.stats["read_error"] = f"read: {e}"

    def handle(self, line, gen):
        """One JSON line; False ends the connection."""
        line = line.strip()
        if not line:
            return True
        try:
            r = json.loads(line)
        except ValueError:
            return True
        if r.get("error"):
            self.stats["read_error"] = f"server: {r['error']}"
            return False
        with self.lock:
            if gen != self.gen:
                return False
            tm = self.timemap
        try:
            self.on_result(r, tm, time.monotonic())
        except Exception:  # noqa: BLE001 - one bad result must not end the stream
            log.exception("%s: Apple result handling failed", self.name)
        return True


class _suppress:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return exc[0] is not None and issubclass(exc[0], Exception)

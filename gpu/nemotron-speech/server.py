#!/usr/bin/env python3
"""captions-dvr NVIDIA speech server: English captions from
nvidia/nemotron-speech-streaming-en-0.6b (cache-aware streaming RNNT with
punctuation and capitals) on one GPU, speaking the protocol of the Apple
speech server (mac/apple-speech, relay/apple.py), so the relay uses it as
"asr": "apple" with apple_url pointing here:

  POST /v1/stream?locale=en-US[&volatile=0|1][&fast=0|1]
       body: 16 kHz mono s16le PCM, raw, until the client closes
       -> 200 application/x-ndjson, one line per result:
          {"final":true,"text":"...","start":1.2,"end":3.48,"words":[["Hello",1.2,1.52],...]}
          {"final":false,...}      (volatile: the utterance so far)
          {"error":"..."}          (then the server closes)
          times in seconds from the start of this connection's audio
       -> 503 {"error":"busy: ..."} at MAX_SESSIONS, or while the model loads
       -> 400 for a locale that isn't English
  GET /health -> {"ok":true,"backend":"apple","engine":"nemotron","api":2,"speech":["en-US"],
                  "translation_to_en":{},"sessions":N,...}

"backend" is "apple" because the relay checks for it; "engine" says what
this one is. fast= is accepted and ignored (the chunk size sets latency).
English only: /health lists only en-US, so the relay (apple.supports) keeps
other languages on its own speech server.

All streams share one model: a single GPU thread takes every stream that
has a full chunk of new audio and runs them through the encoder and the
greedy RNNT decoder as one batch, each with its own caches.

A final result goes out at a sentence end (".", "?" or "!" once the next
word has started), after FINAL_PAUSE_S of audio without new words, or when
the utterance passes MAX_WORDS / MAX_SPAN_S.

Environment:
  PORT (8098), HOST (0.0.0.0), MAX_SESSIONS (128)
  MAX_BATCH (256: streams per GPU step; more ready streams run in further steps.
             A step that runs out of GPU memory is retried in halves.)
  NEMOTRON_MODEL      .nemo path or Hugging Face name (nvidia/nemotron-speech-streaming-en-0.6b)
  NEMOTRON_CHUNK_MS   80, 160, 560 (default) or 1120: att_context_size [70, ms/80-1]
  NEMOTRON_ATT_CONTEXT  e.g. "70,6" (overrides NEMOTRON_CHUNK_MS)
  NEMOTRON_AMP        bf16 (default where the GPU has it, else fp32), fp32 or fp16
  NEMOTRON_DEVICE     cuda (default) or cpu
  FINAL_PAUSE_S (1.2), MAX_WORDS (40), MAX_SPAN_S (12), MAX_BEHIND_S (10: older audio is dropped)
  BATCH_WAIT_MS (15: after the first stream is ready, wait this long for others)
  VOLATILE (1)
"""
import asyncio
import collections
import json
import logging
import math
import os
import re
import threading
import time
import urllib.parse

import numpy as np

SR = 16000
API = 2      # 2: the Apple server's API with a language catalog (here English only)
VERSION = "0.2"
log = logging.getLogger("nemotron")


class Config:
    def __init__(self, env=None):
        e = os.environ if env is None else env
        self.host = e.get("HOST", "0.0.0.0")
        self.port = int(e.get("PORT", "8098"))
        self.max_sessions = int(e.get("MAX_SESSIONS", "128"))
        self.max_batch = int(e.get("MAX_BATCH", "256"))
        self.pause = float(e.get("FINAL_PAUSE_S", "1.2"))
        self.max_words = int(e.get("MAX_WORDS", "40"))
        self.max_span = float(e.get("MAX_SPAN_S", "12"))
        self.max_behind = float(e.get("MAX_BEHIND_S", "10"))
        self.batch_wait = float(e.get("BATCH_WAIT_MS", "15")) / 1000
        self.volatile = e.get("VOLATILE", "1") == "1"


def r3(x):
    return round(float(x), 3)


# ---------------------------------------------------------- transcript ---

ABBREV = {"mr.", "mrs.", "ms.", "dr.", "st.", "jr.", "sr.", "vs.", "no.", "gov.", "sen.", "rep.", "gen.",
          "lt.", "col.", "sgt.", "capt.", "prof.", "inc.", "co.", "corp.", "ltd.", "mt.", "ft.", "jan.", "feb.",
          "aug.", "sept.", "oct.", "nov.", "dec.", "etc."}


def ends_sentence(word):
    w = word.rstrip("\"')]”’")
    if not w.endswith((".", "?", "!")):
        return False
    if w.endswith("."):
        low = w.lower()
        if low in ABBREV or re.fullmatch(r"(?:[A-Za-z]\.)+", w):   # Mr. / U.S. / J.
            return False
    return True


class Transcript:
    """Word pieces (SentencePiece, "▁" starts a word) -> words with times
    -> utterances, cut into final results."""

    def __init__(self, frame_s, pause=0.5, max_words=40, max_span=12.0):
        self.frame_s, self.pause, self.max_words, self.max_span = frame_s, pause, max_words, max_span
        self.words = []        # [text, start, end] not yet final
        self.brk = True        # the next piece starts a word
        self.changed = False

    def add(self, pieces):
        """pieces: [(piece, t)], t = stream seconds of the frame it came on."""
        for p, t in pieces:
            if not p or (p.startswith("<") and p.endswith(">")):
                continue   # <unk>, byte pieces, specials
            if p[0] in "▁ ":
                self.brk = True
                p = p.lstrip("▁ ")
            if not p:
                continue
            if not self.words and not self.brk and not any(c.isalnum() for c in p):
                # Punctuation for an utterance that already went out (the
                # model often decides on the "." only when speech resumes).
                continue
            if self.brk or not self.words:
                self.words.append([p, t, t + self.frame_s])
            else:
                w = self.words[-1]
                w[0] += p
                w[2] = max(w[2], t + self.frame_s)
            self.brk = False
            self.changed = True

    def cut(self, now, closing=False):
        """Utterances that are final at stream time now (list of word lists)."""
        out = []
        while True:
            i = next((k for k, w in enumerate(self.words[:-1]) if ends_sentence(w[0])), None)
            if i is None:
                break
            out.append(self.words[:i + 1])
            self.words = self.words[i + 1:]
        if self.words and (closing or now - self.words[-1][2] >= self.pause):
            out.append(self.words)
            self.words = []
            self.brk = False   # what follows a final without a word start is its late punctuation
        elif len(self.words) > 1 and (len(self.words) > self.max_words
                                      or self.words[-1][2] - self.words[0][1] > self.max_span):
            out.append(self.words[:-1])    # the last word may still grow
            self.words = self.words[-1:]
        return out

    @staticmethod
    def result(words, final):
        # A result may start mid-sentence, where the model writes lowercase;
        # captions start with a capital, as the Mac's do.
        words = [list(w) for w in words]
        words[0][0] = words[0][0][:1].upper() + words[0][0][1:]
        return {"final": final, "text": " ".join(w[0] for w in words), "start": r3(words[0][1]),
                "end": r3(words[-1][2]), "words": [[w[0], r3(w[1]), r3(w[2])] for w in words]}


# ------------------------------------------------------------- session ---

class Session:
    """One connection. Audio is appended by the event loop, consumed by the
    GPU thread: buf (guarded by lock) starts engine.prefix samples before
    stream time t, the time of the next chunk's first frame."""

    def __init__(self, sid, peer, engine, cfg, volatile):
        self.id, self.peer, self.engine, self.cfg, self.volatile = sid, peer, engine, cfg, volatile
        self.lock = threading.Lock()
        self.buf = np.zeros(engine.prefix, np.float32)
        self.carry = b""
        self.received = 0
        self.t = 0.0
        self.state = engine.new_state()
        self.tr = Transcript(engine.frame_s, cfg.pause, cfg.max_words, cfg.max_span)
        self.finals = 0
        self.last_end = 0.0
        self.dropped = 0.0
        self.drop_logged = 0.0
        self.steps = 0
        self.closing = False     # client finished sending
        self.done = False        # GPU thread is through with it
        self.opened = time.monotonic()
        self.finished = None     # asyncio.Event, set when done
        self.writer = None

    def feed(self, data):
        data = self.carry + data
        n = len(data) // 2 * 2
        self.carry = data[n:]
        if not n:
            return
        x = np.frombuffer(data[:n], "<i2").astype(np.float32) / 32768
        with self.lock:
            self.buf = np.concatenate([self.buf, x])
            self.received += len(x)

    def pad(self):
        """At the end: silence so the last audio fills a chunk."""
        with self.lock:
            self.buf = np.concatenate([self.buf, np.zeros(self.engine.window, np.float32)])

    def ready(self):
        return not self.done and len(self.buf) >= self.engine.window

    def take(self):
        with self.lock:
            return self.buf[:self.engine.window].copy()

    def advance(self, n=1):
        step = self.engine.step
        with self.lock:
            self.buf = self.buf[n * step:]
        self.t += n * step / SR

    def behind(self):
        return max(0.0, (len(self.buf) - self.engine.prefix) / SR)

    def status(self):
        audio = self.received / SR
        return {"id": self.id, "peer": self.peer, "audio_s": r3(audio), "finals": self.finals,
                "lag_s": r3(max(0.0, audio - self.last_end)), "behind_s": r3(self.behind()),
                "dropped_s": r3(self.dropped), "age_s": r3(time.monotonic() - self.opened)}


# -------------------------------------------------------------- server ---

class Server:
    def __init__(self, cfg=None, engine=None, loader=None):
        self.cfg = cfg or Config()
        self.engine = engine
        self.loader = loader
        self.load_error = None
        self.sessions = {}
        self.next_id = 0
        self.cond = threading.Condition()
        self.stopping = False
        self.loop = None
        self.srv = None
        self.port = None
        self.started = time.monotonic()
        self.st = {"steps": 0, "stream_steps": 0, "streams_total": 0, "refused": 0, "dropped_s": 0.0,
                   "errors": 0}
        self.step_ms = collections.deque(maxlen=500)
        self.batches = collections.deque(maxlen=500)
        self.busy = collections.deque(maxlen=2000)   # (end monotonic, seconds)

    # ------------------------------------------------------------ run ---

    async def start(self):
        self.loop = asyncio.get_running_loop()
        self.srv = await asyncio.start_server(self.client, self.cfg.host, self.cfg.port)
        self.port = self.srv.sockets[0].getsockname()[1]
        threading.Thread(target=self.gpu_loop, name="gpu", daemon=True).start()
        if self.engine is None and self.loader is not None:
            threading.Thread(target=self.load, name="load", daemon=True).start()
        log.info("listening on port %d, up to %d streams", self.port, self.cfg.max_sessions)
        return self

    def load(self):
        try:
            t0 = time.monotonic()
            engine = self.loader()
            with self.cond:
                self.engine = engine
                self.cond.notify_all()
            log.info("model ready in %.0f s: %s", time.monotonic() - t0, json.dumps(engine.info))
        except Exception as e:  # noqa: BLE001 - reported on /health
            log.exception("model failed to load")
            self.load_error = f"model failed to load: {type(e).__name__}: {e}"

    def stop(self):
        self.stopping = True
        with self.cond:
            self.cond.notify_all()
        if self.srv:
            self.srv.close()

    # ----------------------------------------------------------- http ---

    async def client(self, reader, writer):
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
            writer.close()
            return
        first = head.split(b"\r\n", 1)[0].decode("latin-1").split()
        if len(first) < 2:
            return await self.reply(writer, 400, {"error": "bad request"})
        method, target = first[0], urllib.parse.urlsplit(first[1])
        q = dict(urllib.parse.parse_qsl(target.query))
        if method == "GET" and target.path == "/health":
            return await self.reply(writer, 200, self.health())
        if method == "POST" and target.path == "/v1/stream":
            return await self.stream(reader, writer, q)
        await self.reply(writer, 404, {"error": "not found"})

    async def reply(self, writer, code, obj):
        body = json.dumps(obj, sort_keys=True).encode()
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 503: "Service Unavailable"}.get(code, "Error")
        writer.write(f"HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\n"
                     f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
        try:
            await writer.drain()
        except ConnectionError:
            pass
        writer.close()

    def health(self):
        with self.cond:
            sessions = list(self.sessions.values())
        steps = sorted(self.step_ms)
        now = time.monotonic()
        busy = sum(d for t, d in self.busy if t > now - 10)
        h = {"ok": self.engine is not None and self.load_error is None, "backend": "apple", "engine": "nemotron",
             "api": API, "version": VERSION, "locale": "en-US", "installed": ["en-US"],
             "speech": ["en-US"], "speech_installed": ["en-US"], "dictation": [], "dictation_installed": [],
             "translation_to_en": {},
             "sessions": len(sessions), "max_sessions": self.cfg.max_sessions,
             "streams": [s.status() for s in sessions], "uptime_s": round(now - self.started),
             "final_pause_s": self.cfg.pause, **self.st,
             "step_ms_p50": r3(steps[len(steps) // 2]) if steps else None,
             "step_ms_p95": r3(steps[min(len(steps) - 1, int(len(steps) * 0.95))]) if steps else None,
             "batch_avg": r3(sum(self.batches) / len(self.batches)) if self.batches else None,
             "gpu_busy": r3(min(1.0, busy / min(10.0, max(0.001, now - self.started))))}
        h["dropped_s"] = r3(h["dropped_s"])
        if self.engine is not None:
            h.update(getattr(self.engine, "info", {}))
            if hasattr(self.engine, "memory"):
                h.update(self.engine.memory())
        elif self.load_error:
            h["error"] = self.load_error
        else:
            h["loading"] = True
        return h

    async def stream(self, reader, writer, q):
        locale = q.get("locale", "en-US")
        if not locale.lower().startswith("en"):
            return await self.reply(writer, 400, {"error": f"locale {locale}: this server is English only "
                                                           "(the relay keeps other languages on its own speech server)"})
        if self.load_error:
            return await self.reply(writer, 503, {"error": self.load_error})
        if self.engine is None:
            return await self.reply(writer, 503, {"error": "model loading"})
        peer = (writer.get_extra_info("peername") or ("?",))[0]
        with self.cond:
            if len(self.sessions) >= self.cfg.max_sessions:
                self.st["refused"] += 1
                busy = True
            else:
                busy = False
                self.next_id += 1
                s = Session(self.next_id, peer, self.engine, self.cfg,
                            q["volatile"] == "1" if "volatile" in q else self.cfg.volatile)
                s.finished = asyncio.Event()
                s.writer = writer
                self.sessions[s.id] = s
                self.st["streams_total"] += 1
        if busy:
            return await self.reply(writer, 503, {"error": f"busy: {self.cfg.max_sessions} streams already "
                                                           "(MAX_SESSIONS)"})
        log.info("#%d %s: stream open", s.id, peer)
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\n"
                     b"Connection: close\r\n\r\n")
        clean = True
        try:
            while True:   # (body bytes that came with the head are still in reader)
                data = await reader.read(65536)
                if not data:
                    break
                s.feed(data)
                with self.cond:
                    self.cond.notify()
        except (ConnectionError, OSError):
            clean = False
        if clean:
            s.pad()
        with self.cond:
            s.closing = True
            if not clean:
                s.done = True
            self.cond.notify()
        if clean:
            try:
                await asyncio.wait_for(s.finished.wait(), 30)
            except asyncio.TimeoutError:
                pass
        with self.cond:
            s.done = True
            self.sessions.pop(s.id, None)
        try:
            await writer.drain()
        except ConnectionError:
            pass
        writer.close()
        log.info("#%d %s: stream closed after %.0f s of audio, %d finals%s", s.id, peer, s.received / SR,
                 s.finals, f", {s.dropped:.1f} s dropped" if s.dropped else "")

    def send(self, s, obj):
        """From the GPU thread: one JSON line to the session's client."""
        data = json.dumps(obj, separators=(",", ":")).encode() + b"\n"
        self.loop.call_soon_threadsafe(self._write, s, data)

    @staticmethod
    def _write(s, data):
        if s.writer is not None and not s.writer.is_closing():
            s.writer.write(data)

    # ------------------------------------------------------------ GPU ---

    def gpu_loop(self):
        while not self.stopping:
            with self.cond:
                self.cond.wait_for(lambda: self.stopping or self.work(), timeout=0.2)
                sessions = list(self.sessions.values())
            if self.stopping or self.engine is None:
                continue
            ready = [s for s in sessions if s.ready()]
            if ready and self.cfg.batch_wait and len(ready) < min(self.cfg.max_batch,
                                                                  sum(not s.closing for s in sessions)):
                time.sleep(self.cfg.batch_wait)   # others are about to be ready: one batch
                ready = [s for s in sessions if s.ready()]
            for s in ready:
                self.trim(s)
            ready.sort(key=lambda s: -len(s.buf))
            if ready:
                self.run(ready[:self.cfg.max_batch])
            for s in sessions:
                if s.closing and not s.done and not s.ready():
                    self.finish(s)

    def work(self):
        return self.engine is not None and any(s.ready() or (s.closing and not s.done)
                                               for s in self.sessions.values())

    def trim(self, s):
        """Too far behind: drop the oldest audio (whole chunks; times stay right)."""
        e = self.engine
        over = len(s.buf) - e.window - self.cfg.max_behind * SR
        if over > 0:
            n = math.ceil(over / e.step)
            s.advance(n)
            s.dropped += n * e.step / SR
            self.st["dropped_s"] += n * e.step / SR
            now = time.monotonic()
            if now - s.drop_logged > 10:   # once per 10 s per stream
                s.drop_logged = now
                log.warning("#%d: more than %.1f s behind, dropping old audio (%.1f s so far)", s.id,
                            self.cfg.max_behind, s.dropped)

    def run(self, batch):
        e = self.engine
        windows = np.stack([s.take() for s in batch])
        t0 = time.perf_counter()
        try:
            out = e.run([s.state for s in batch], windows)
        except Exception as ex:  # noqa: BLE001 - fail these streams, keep serving
            if "OutOfMemory" in type(ex).__name__ and len(batch) > 1:
                # Out of GPU memory: the same streams in two smaller steps
                # (the states are only replaced when a step succeeds).
                half = len(batch) // 2
                self.st["oom_splits"] = self.st.get("oom_splits", 0) + 1
                if hasattr(e, "free"):
                    e.free()
                if self.st["oom_splits"] in (1, 10, 100) or self.st["oom_splits"] % 1000 == 0:
                    log.warning("out of GPU memory with %d streams in a step (%d times): splitting; "
                                "lower MAX_BATCH", len(batch), self.st["oom_splits"])
                self.run(batch[:half])
                self.run(batch[half:])
                return
            log.exception("step failed (%d streams)", len(batch))
            self.st["errors"] += 1
            for s in batch:
                self.send(s, {"error": f"step failed: {type(ex).__name__}: {ex}"})
                with self.cond:
                    s.done = True
                self.loop.call_soon_threadsafe(self.close_writer, s)
            return
        dt = time.perf_counter() - t0
        self.step_ms.append(dt * 1000)
        self.batches.append(len(batch))
        self.busy.append((time.monotonic(), dt))
        self.st["steps"] += 1
        self.st["stream_steps"] += len(batch)
        for s, pieces in zip(batch, out):
            t = s.t
            s.advance()
            s.steps += 1
            s.tr.add([(p, t + off) for p, off in pieces])
            self.emit(s)

    def emit(self, s, closing=False):
        for words in s.tr.cut(s.t, closing):
            r = Transcript.result(words, True)
            s.finals += 1
            s.last_end = r["end"]
            self.send(s, r)
        if s.volatile and s.tr.changed and s.tr.words:
            self.send(s, Transcript.result(s.tr.words, False))
        s.tr.changed = False

    def finish(self, s):
        self.emit(s, closing=True)
        with self.cond:
            s.done = True
        self.loop.call_soon_threadsafe(s.finished.set)

    @staticmethod
    def close_writer(s):
        if s.finished is not None:
            s.finished.set()
        if s.writer is not None:
            s.writer.close()


# ---------------------------------------------------------------- main ---

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(name)s: %(message)s")
    cfg = Config()

    def loader():
        import engine
        return engine.from_env()

    async def amain():
        srv = await Server(cfg, loader=loader).start()
        await asyncio.Event().wait()
        srv.stop()

    log.info("nemotron-speech %s", VERSION)
    asyncio.run(amain())


if __name__ == "__main__":
    main()

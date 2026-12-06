#!/usr/bin/env python3
"""Capacity of the Apple speech server with live channels, one per stream.

Unlike apple_bench.py (one recording sent to every stream), each stream here
is fed from its own live source: a decoder process per source pulls the live
stream (PyAV, audio only, 16 kHz mono) for the whole run, and at each level
the first N working sources are streamed to the server in real time (a 4 s
start buffer, then 20 ms pieces at the audio's pace). No two streams carry
the same audio.

Per level: finals, latency (the last sample of a final's speech sent ->
the final received) p50/p95/max, finals later than --delay (a relay at that
video delay shows them late) and later than --delay + --max-late (dropped),
words per stream-minute, source stalls, the server's lag, docker host CPU
and network. With --ref-url, the first --ref streams also go to a second
server (e.g. the NVIDIA one) with the same audio at the same time, and the
two transcripts are compared (word error rate of Apple against it, numbers
left out; both lowercased, punctuation removed).

  python3 bench/apple_live.py --url http://mac:8098 --sources live.json \\
      --levels 64,128,160,176 --seconds 90 --ref-url http://gpu:8098 --ref 5

--sources: JSON list of {"name", "url", "ua"?, "ref"?} (referer), working
ones first; extra ones replace sources that die.
"""
import argparse
import collections
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "relay"))
import apple  # noqa: E402

SR = 16000
PIECE = SR // 50          # 20 ms
PIECE_BYTES = PIECE * 2


# ------------------------------------------------------------ decoder ---

def lightest(url, ua, ref):
    """An HLS master playlist's audio-only rendition, else its variant with
    the lowest BANDWIDTH (the audio is the same; the video is what costs),
    so 150+ sources don't pull 150+ HD videos. Other URLs as they are."""
    try:
        h = {"User-Agent": ua or "Mozilla/5.0"}
        if ref:
            h["Referer"] = ref
        with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=10) as r:
            base, text = r.geturl(), r.read(200000).decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - let the demuxer try it
        return url
    if "#EXT-X-STREAM-INF" not in text:
        return url
    lines = text.splitlines()
    for line in lines:
        if line.startswith("#EXT-X-MEDIA:") and "TYPE=AUDIO" in line and 'URI="' in line:
            return urllib.parse.urljoin(base, line.split('URI="', 1)[1].split('"', 1)[0])
    best = None
    for i, line in enumerate(lines):
        if line.startswith("#EXT-X-STREAM-INF"):
            m = re.search(r"[:,]BANDWIDTH=(\d+)", line)
            uri = next((x.strip() for x in lines[i + 1:] if x.strip() and not x.startswith("#")), None)
            if uri and (best is None or int(m.group(1) if m else 1e12) < best[0]):
                best = (int(m.group(1)) if m else 10**12, uri)
    return urllib.parse.urljoin(base, best[1]) if best else url


def decode(url, ua, ref):
    """Child process: the source's audio as s16le 16 kHz mono on stdout,
    reopened after errors, until killed."""
    import av
    out = sys.stdout.buffer
    url = lightest(url, ua, ref)
    print(f"reading {url}", file=sys.stderr, flush=True)
    while True:
        opts = {"rw_timeout": "15000000"}
        if ua:
            opts["user_agent"] = ua
        if ref:
            opts["headers"] = f"Referer: {ref}\r\n"
        try:
            c = av.open(url, options=opts, timeout=(15, 15))
            a = c.streams.audio[0]
            rs = av.AudioResampler(format="s16", layout="mono", rate=SR)
            for fr in c.decode(a):   # demux(a) discards the other streams
                for o in rs.resample(fr):
                    out.write(o.to_ndarray().astype("<i2").tobytes())
                out.flush()
            c.close()
            print("source ended, reopening", file=sys.stderr, flush=True)
        except BrokenPipeError:
            return
        except Exception as e:  # noqa: BLE001 - live sources fail; reopen
            print(f"error: {e}", file=sys.stderr, flush=True)
        time.sleep(2)


class Source:
    """A decoder process and the newest audio it delivered (up to 30 s)."""

    def __init__(self, s):
        self.name, self.url = s["name"], s["url"]
        cmd = [sys.executable, os.path.abspath(__file__), "--decode", s["url"],
               "--ua", s.get("ua") or "", "--referer", s.get("ref") or ""]
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self.buf = collections.deque(maxlen=30 * 50)
        self.lock = threading.Lock()
        self.last = 0.0           # monotonic time of the last audio
        self.total = 0
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        rest = b""
        while True:
            b = self.p.stdout.read(8192)
            if not b:
                return
            rest += b
            n = len(rest) // PIECE_BYTES * PIECE_BYTES
            with self.lock:
                for i in range(0, n, PIECE_BYTES):
                    self.buf.append(rest[i:i + PIECE_BYTES])
                self.total += n // 2
                self.last = time.monotonic()
            rest = rest[n:]

    def alive(self):
        return self.total > 0 and time.monotonic() - self.last < 15 and not self.dropped

    dropped = None   # why the source is not used (slow, a duplicate)

    def clear(self):
        with self.lock:
            self.buf.clear()

    def take(self):
        with self.lock:
            return self.buf.popleft() if self.buf else None

    def buffered(self):
        with self.lock:
            return len(self.buf) / 50

    def stop(self):
        self.p.kill()


# ------------------------------------------------------------- stream ---

class Side:
    """One server connection of a stream, with its results."""

    def __init__(self, url, name):
        self.stop = threading.Event()
        self.latency, self.texts, self.words = [], [], 0
        self.stream = apple.Stream(url, self.result, self.stop, name, "en")

    def result(self, r, tm, at):
        if not r.get("final"):
            return
        w = tm.wall(float(r["end"]))
        if w is not None:
            self.latency.append(at - w)
        t = r.get("text", "")
        self.texts.append(t)
        self.words += len(t.split())


class One:
    def __init__(self, src, url, k, ref_url=None):
        self.src, self.k = src, k
        self.apple = Side(url, f"live{k}")
        self.ref = Side(ref_url, f"ref{k}") if ref_url else None
        self.failed, self.stall_s, self.sent_s = None, 0.0, 0.0

    def run(self, seconds):
        sides = [self.apple] + ([self.ref] if self.ref else [])
        for s in sides:
            s.stream.start()
        end = time.monotonic() + 10
        while not all(s.stream.connected for s in sides):
            if time.monotonic() > end:
                self.failed = "apple: " + str(self.apple.stream.stats.get("last_error") or "no connection") \
                    if not self.apple.stream.connected else "ref: no connection"
                for s in sides:
                    s.stop.set()
                return
            time.sleep(0.05)
        self.src.clear()
        end = time.monotonic() + 15
        while self.src.buffered() < 4 and time.monotonic() < end:
            time.sleep(0.1)
        n, total, t0, first = 0, int(seconds * SR), time.monotonic(), True
        deadline = t0 + seconds + 30
        while n < total and time.monotonic() < deadline:
            b = self.src.take()
            if b is None:        # the source is behind: wait for it
                time.sleep(0.02)
                self.stall_s += 0.02
                t0 += 0.02
                continue
            x = np.frombuffer(b, "<i2").astype(np.float32) / 32768
            for s in sides:
                s.stream.feed(0 if first else None, x)
            first = False
            n += len(x)
            wait = t0 + n / SR - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        self.sent_s = n / SR
        time.sleep(4)   # the last finals
        for s in sides:
            s.stop.set()


# ------------------------------------------------------------ compare ---

NUMBER_WORDS = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                   "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy "
                   "eighty ninety hundred thousand million billion trillion percent".split())


def norm(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^\w\s']", " ", text)
    return [w.strip("'") for w in text.split()
            if w.strip("'") and not re.search(r"\d", w) and w.strip("'") not in NUMBER_WORDS]


def wer(ref, hyp):
    """(edit distance / len(ref), len(ref), len(hyp)) by word edit distance."""
    n, m = len(ref), len(hyp)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j - 1] + (ref[i - 1] != hyp[j - 1]), prev[j] + 1, cur[j - 1] + 1)
        prev = cur
    return prev[m] / max(1, n), n, m


# --------------------------------------------------------------- host ---

def host_counters():
    with open("/proc/stat") as f:
        cpu = [int(x) for x in f.readline().split()[1:]]
    rx = 0
    with open("/proc/net/dev") as f:
        for line in f.readlines()[2:]:
            name, data = line.split(":", 1)
            if name.strip() not in ("lo",) and not name.strip().startswith(("veth", "docker", "br-")):
                rx += int(data.split()[0])
    return cpu, rx, time.monotonic()


def host_usage(a, b):
    busy = lambda c: sum(c) - c[3] - c[4]   # noqa: E731 - all but idle and iowait
    cpu = (busy(b[0]) - busy(a[0])) / max(1, sum(b[0]) - sum(a[0])) * 100
    mbit = (b[1] - a[1]) * 8 / 1e6 / max(0.001, b[2] - a[2])
    return cpu, mbit


def health(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=5) as r:
            return json.load(r)
    except Exception:  # noqa: BLE001
        return {}


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


# --------------------------------------------------------------- main ---

def envelope(src, seconds=30):
    """Log energy per 50 ms of the source's newest audio, normalized."""
    with src.lock:
        b = b"".join(list(src.buf)[-seconds * 50:])
    x = np.frombuffer(b, "<i2").astype(np.float32)
    n = len(x) // 800
    if n < 200:
        return None
    e = np.log(np.mean(x[:n * 800].reshape(n, 800) ** 2, axis=1) + 1.0)
    e -= e.mean()
    sd = e.std()
    return e / sd if sd > 0 else None


def best_corr(a, b, max_lag=300, min_overlap=200):
    """Highest Pearson correlation of a and b over lags within +-max_lag
    frames with at least min_overlap frames overlapping."""
    best = -1.0
    for lag in range(-max_lag, max_lag + 1, 1):
        x, y = (a[lag:], b) if lag >= 0 else (a, b[-lag:])
        m = min(len(x), len(y))
        if m < min_overlap:
            continue
        x, y = x[:m], y[:m]
        sx, sy = x.std(), y.std()
        if sx > 0 and sy > 0:
            best = max(best, float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy)))
    return best


def duplicates(sources, limit=0.6):
    """Sources carrying the same programme as an earlier one (simulcasts,
    the same feed under two names): their energy envelopes over the last
    30 s match (Pearson r over limit) at some lag within 15 s. Returns
    {index: (earlier index, r)}. A cheap screen (r at the best FFT lag over
    0.45) picks the pairs that get the full check."""
    env = [envelope(s) if s is not None else None for s in sources]
    dup = {}
    for i, a in enumerate(env):
        if a is None:
            continue
        for j in range(i):
            b = env[j]
            if b is None or j in dup:
                continue
            m = min(len(a), len(b))
            cc = np.fft.irfft(np.fft.rfft(a[-m:], 2 * m) * np.conj(np.fft.rfft(b[-m:], 2 * m)), 2 * m) / m
            if max(cc[:300].max(), cc[-300:].max()) < 0.45:
                continue
            r = best_corr(a, b)
            if r > limit:
                dup[i] = (j, r)
                break
    return dup


def level(a, sources, n):
    live = [s for s in sources if s.alive()]
    if len(live) < n:
        print(f"  only {len(live)} sources deliver audio now: running {len(live)} streams", flush=True)
        n = len(live)
    ones = [One(s, a.url, k, a.ref_url if k < a.ref else None) for k, s in enumerate(live[:n])]
    threads = [threading.Thread(target=o.run, args=(a.seconds,), daemon=True) for o in ones]
    h0 = host_counters()
    for t in threads:
        t.start()
        time.sleep(min(0.2, 20 / n))
    lag, sessions = [], []

    def watch():
        while any(t.is_alive() for t in threads):
            h = health(a.url)
            lag.extend(s.get("lag_s", 0) for s in h.get("streams", []))
            sessions.append(h.get("sessions", 0))
            time.sleep(2)
    w = threading.Thread(target=watch, daemon=True)
    w.start()
    for t in threads:
        t.join()
    cpu, mbit = host_usage(h0, host_counters())
    ok = [o for o in ones if not o.failed]
    lat = [x for o in ok for x in o.apple.latency]
    minutes = sum(o.sent_s for o in ok) / 60
    refs = []
    for o in ones:
        if o.ref and not o.failed:
            e, nr, nh = wer(norm(" ".join(o.ref.texts)), norm(" ".join(o.apple.texts)))
            refs.append({"name": o.src.name, "wer": e, "ref_words": nr, "apple_words": nh,
                         "apple": " ".join(o.apple.texts), "nvidia": " ".join(o.ref.texts)})
    return {
        "streams": n, "failed": [o.failed for o in ones if o.failed],
        "reconnects": sum(max(0, o.apple.stream.stats["connects"] - 1) for o in ok),
        "server_dropped_s": sum(o.apple.stream.stats["dropped_s"] for o in ok),
        "finals": len(lat), "lat_p50": statistics.median(lat) if lat else float("nan"),
        "lat_p95": pct(lat, 95), "lat_max": max(lat) if lat else float("nan"),
        "late": sum(x > a.delay for x in lat), "dropped": sum(x > a.delay + a.max_late for x in lat),
        "wpm": sum(o.apple.words for o in ok) / max(0.01, minutes),
        "silent_streams": sum(1 for o in ok if not o.apple.texts),
        "stall_s": sum(o.stall_s for o in ones), "stalled_streams": sum(o.stall_s > 1 for o in ones),
        "lag_max": max(lag) if lag else float("nan"), "sessions_max": max(sessions or [0]),
        "cpu": cpu, "mbit": mbit, "refs": refs, "names": [o.src.name for o in ones],
    }


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--decode":
        ap = argparse.ArgumentParser()
        ap.add_argument("--decode")
        ap.add_argument("--ua")
        ap.add_argument("--referer")
        d = ap.parse_args()
        return decode(d.decode, d.ua, d.referer)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8098")
    ap.add_argument("--sources", required=True)
    ap.add_argument("--levels", default="16,32,64,128")
    ap.add_argument("--seconds", type=float, default=90, help="audio per stream and level (default 90)")
    ap.add_argument("--spare", type=int, default=24, help="sources started beyond the largest level")
    ap.add_argument("--delay", type=float, default=6.0, help="relay video delay: later finals count as late")
    ap.add_argument("--max-late", type=float, default=8.0, help="beyond delay + this: dropped (APPLE_MAX_LATE)")
    ap.add_argument("--ref-url", help="second server for the first --ref streams (same audio), to compare text")
    ap.add_argument("--ref", type=int, default=0)
    ap.add_argument("--out", help="write each level's results (JSON lines) here")
    a = ap.parse_args()
    apple.FAST = True
    h = health(a.url)
    print("server:", json.dumps({k: h.get(k) for k in ("backend", "api", "sessions", "max_sessions")}), flush=True)
    if a.ref_url:
        r = health(a.ref_url)
        print("ref server:", json.dumps({k: r.get(k) for k in ("backend", "engine", "api", "sessions", "gpu")}),
              flush=True)
    levels = [int(x) for x in a.levels.split(",")]
    srcs = json.load(open(a.sources))[:max(levels) + a.spare]
    print(f"starting {len(srcs)} live sources ...", flush=True)
    sources = [Source(s) for s in srcs]
    end = time.monotonic() + 60
    while time.monotonic() < end and sum(s.alive() for s in sources) < max(levels):
        time.sleep(2)
    print(f"{sum(s.alive() for s in sources)} of {len(sources)} deliver audio", flush=True)
    # 40 s more: the audio each delivers in that time (real time or not),
    # and 30 s of it to find simulcasts.
    t0, before = time.monotonic(), [s.total for s in sources]
    time.sleep(40)
    for s, b in zip(sources, before):
        rate = (s.total - b) / SR / (time.monotonic() - t0)
        if s.alive() and rate < 0.9:
            s.dropped = f"slow ({rate:.2f}x real time)"
            print(f"  {s.dropped}, not used: {s.name!r}", flush=True)
    for i, (j, r) in sorted(duplicates([s if not s.dropped else None for s in sources]).items()):
        sources[i].dropped = f"same programme as {sources[j].name!r} (r={r:.2f})"
        print(f"  {sources[i].dropped}, not used: {sources[i].name!r}", flush=True)
    for s in sources:
        if s.dropped:
            s.stop()
    print(f"{sum(s.alive() for s in sources)} distinct sources in real time", flush=True)
    print(f"\n{'streams':>7} {'finals':>6} {'p50':>5} {'p95':>5} {'max':>5} {'late':>5} {'drop':>5} "
          f"{'wpm':>4} {'silent':>6} {'stalls':>6} {'lag':>5} {'cpu%':>4} {'Mbit':>5}  ref WER (Apple vs ref)  result",
          flush=True)
    try:
        for n in levels:
            if a.ref_url:
                r = health(a.ref_url)
                print(f"  ref server: {r.get('engine')}, up {r.get('uptime_s')} s, {r.get('sessions')} sessions",
                      flush=True)
            r = level(a, sources, n)
            refs = " ".join(f"{x['wer']:.0%}" for x in r["refs"])
            bad = (r["failed"] or r["reconnects"] or r["server_dropped_s"] or r["dropped"]
                   or r["late"] > 0.05 * max(1, r["finals"]) or r["silent_streams"] > 0.3 * r["streams"])
            print(f"{r['streams']:>7} {r['finals']:>6} {r['lat_p50']:>5.2f} {r['lat_p95']:>5.2f} {r['lat_max']:>5.1f} "
                  f"{r['late']:>5} {r['dropped']:>5} {r['wpm']:>4.0f} {r['silent_streams']:>6} "
                  f"{r['stalled_streams']:>6} {r['lag_max']:>5.1f} {r['cpu']:>4.0f} {r['mbit']:>5.0f}  "
                  f"{refs or '-':24} "
                  + (f"BROKEN: failed {len(r['failed'])} ({'; '.join(sorted(set(r['failed'])))}), reconnects "
                     f"{r['reconnects']}, server dropped {r['server_dropped_s']:.0f} s, late {r['late']}, "
                     f"dropped {r['dropped']}, silent {r['silent_streams']}" if bad else "ok"),
                  flush=True)
            if a.out:
                with open(a.out, "a") as f:
                    f.write(json.dumps(r) + "\n")
            time.sleep(3)
    finally:
        for s in sources:
            s.stop()
    print("server after:", json.dumps({k: health(a.url).get(k) for k in ("sessions", "max_sessions")}), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Latency and capacity of the Apple speech server (mac/apple-speech).

Streams English speech in real time to /v1/stream over N connections at
once, N = 1, 2, 4, 8, ... until it breaks (a stream refused or dropped, or
the p95 latency over --max-latency), and prints per level:
  latency   speech end (its last sample sent) -> final result received
  first     speech start sent -> first result (volatile) for it
  lag       how far the server's finals trail the audio sent (/health)

Speech: --wav FILE (16 kHz mono 16-bit), or on a Mac by default a passage
spoken by `say` (several sentences with pauses), looped for --seconds.
By default every stream sends the same audio at (nearly) the same time.
--distinct gives each stream of a level its own --seconds of audio, cut
from --wav without overlap (several files or a directory of them: streams
take them in turn), so no two streams ever send the same speech at once;
a level of N streams needs N x --seconds of recordings.

  python3 bench/apple_bench.py --url http://localhost:8098
  python3 bench/apple_bench.py --url http://mac:8098 --wav speech.wav --levels 1,4,8,12,16
  python3 bench/apple_bench.py --url http://mac:8098 --wav recordings/ --distinct --seconds 90 --levels 64,128
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "relay"))
import apple  # noqa: E402

SR = 16000
PASSAGE = ("Good evening. Here is the news at this hour. [[slnc 900]] "
           "A winter storm moved east overnight, bringing heavy snow to the mountains. [[slnc 700]] "
           "Officials say schools across the county will stay closed through the weekend. [[slnc 1200]] "
           "In other news, the city council approved a new budget on Tuesday. [[slnc 600]] "
           "The plan adds money for roads, parks and public transit. [[slnc 1500]] "
           "Turning to sports, the home team won its third game in a row. [[slnc 800]] "
           "We will have the full forecast after the break. [[slnc 2000]]")


def read_wav(path):
    with wave.open(path) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
            sys.exit(f"{path}: need 16 kHz mono 16-bit (convert: ffmpeg -i in -ar 16000 -ac 1 out.wav)")
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def wav_paths(spec):
    """--wav: files and directories (their *.wav), comma-separated."""
    out = []
    for p in spec.split(","):
        if os.path.isdir(p):
            out += sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".wav"))
        else:
            out.append(p)
    return out


def windows(paths, seconds):
    """Non-overlapping pieces of `seconds` from each file, interleaved across
    the files (piece 0 of every file, then piece 1, ...)."""
    n = int(seconds * SR)
    per = []
    for p in paths:
        x = read_wav(p)
        per.append([x[i:i + n] for i in range(0, len(x) - n + 1, n)])
        print(f"speech: {p}, {len(x) / SR:.1f} s, {len(per[-1])} pieces of {seconds:g} s", flush=True)
    out = []
    for i in range(max(map(len, per), default=0)):
        out += [w[i] for w in per if i < len(w)]
    return out


def load_audio(a):
    if a.wav and (a.distinct or "," in a.wav or os.path.isdir(a.wav)):
        paths = wav_paths(a.wav)
        if a.distinct:
            return windows(paths, a.seconds)
        return np.concatenate([read_wav(p) for p in paths])
    if a.wav:
        path = a.wav
    else:
        if not shutil.which("say"):
            sys.exit("no --wav given and no `say` (not a Mac): pass a 16 kHz mono WAV with English speech")
        path = os.path.join(tempfile.mkdtemp(), "passage.wav")
        print("generating speech with say ...", flush=True)
        subprocess.run(["say", "-o", path, "--data-format=LEI16@16000", PASSAGE], check=True)
    with wave.open(path) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
            sys.exit(f"{path}: need 16 kHz mono 16-bit (convert: ffmpeg -i in -ar 16000 -ac 1 out.wav)")
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    print(f"speech: {path}, {len(x) / SR:.1f} s", flush=True)
    return x


def health(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=3) as r:
            return json.load(r)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


class One:
    """One stream: sends the audio in real time, records result timings."""

    def __init__(self, url, audio, seconds, k, lang="en"):
        self.url, self.audio, self.seconds, self.k = url, audio, seconds, k
        self.stop = threading.Event()
        self.latency, self.first, self.texts = [], [], []
        self.with_words = 0
        self.finals = []
        self.pending_start = None     # (stream s, wall) of the speech now being said, for "first"
        self.failed = None
        self.stream = apple.Stream(url, self.result, self.stop, f"bench{k}", lang)
        self.translate_ms = []

    def result(self, r, tm, at):
        if r.get("final"):
            w = tm.wall(float(r["end"]))
            if w is not None:
                self.latency.append(at - w)
            self.texts.append(r.get("text", ""))
            if r.get("translate_ms") is not None:
                self.translate_ms.append(r["translate_ms"])
            self.finals.append(r)
            self.with_words += bool(r.get("words"))
        else:
            w = tm.wall(float(r["start"]))
            key = round(float(r["start"]), 2)
            if w is not None and key != self.pending_start:
                self.pending_start = key
                self.first.append(at - w)

    def run(self):
        self.stream.start()
        end = time.monotonic() + 10
        while not self.stream.connected:
            if time.monotonic() > end or self.stream.stats["errors"] > 2:
                self.failed = self.stream.stats.get("last_error") or "no connection"
                self.stop.set()
                return
            time.sleep(0.05)
        piece = SR // 50
        n, i, t0 = 0, 0, time.monotonic()
        total = int(self.seconds * SR)
        while n < total and not self.stop.is_set():
            chunk = self.audio[i:i + piece]
            if len(chunk) < piece:
                i = 0
                chunk = self.audio[:piece]
            if not self.stream.feed(0 if n == 0 else None, chunk):
                self.failed = self.stream.stats.get("last_error") or "dropped"
                break
            i += piece
            n += piece
            wait = t0 + n / SR - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        time.sleep(4)   # the last finals
        self.stop.set()


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def level(url, audio, n, seconds, lang="en", shift=0):
    """audio: one array (every stream sends it) or a list of pieces (stream k
    sends piece k + shift)."""
    if isinstance(audio, list):
        if n > len(audio):
            print(f"  only {len(audio)} distinct pieces: {n - len(audio)} streams repeat one", flush=True)
        ones = [One(url, audio[(k + shift) % len(audio)], seconds, k, lang) for k in range(n)]
    else:
        ones = [One(url, audio, seconds, k, lang) for k in range(n)]
    threads = [threading.Thread(target=o.run, daemon=True) for o in ones]
    for i, t in enumerate(threads):
        t.start()
        time.sleep(min(0.2, 20 / n))   # staggered, like channels tuning (all within 20 s)
    lag = []

    def watch():
        while any(t.is_alive() for t in threads):
            h = health(url)
            lag.extend(s.get("lag_s", 0) for s in h.get("streams", []))
            time.sleep(2)
    w = threading.Thread(target=watch, daemon=True)
    w.start()
    for t in threads:
        t.join()
    lat = [x for o in ones for x in o.latency]
    first = [x for o in ones for x in o.first]
    failed = [o.failed for o in ones if o.failed]
    return {"streams": n, "finals": len(lat), "failed": failed,
            "words": sum(o.with_words for o in ones), "first_finals": ones[0].finals,
            "tr_p50": statistics.median([x for o in ones for x in o.translate_ms] or [float("nan")]),
            "lat_p50": statistics.median(lat) if lat else float("nan"), "lat_p95": pct(lat, 95),
            "lat_max": max(lat) if lat else float("nan"),
            "first_p50": statistics.median(first) if first else float("nan"),
            "lag_max": max(lag) if lag else float("nan"), "sample": ones[0].texts[:3]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8098")
    ap.add_argument("--wav", help="16 kHz mono WAV; with --distinct also several (comma-separated) or a directory")
    ap.add_argument("--distinct", action="store_true",
                    help="each stream its own --seconds of the recordings, no two streams the same speech")
    ap.add_argument("--seconds", type=float, default=60, help="audio per stream and level (default 60)")
    ap.add_argument("--levels", default="1,2,4,8,12,16,24,32,48,64")
    ap.add_argument("--lang", default="en", help="audio language; not en: translated to English on the Mac")
    ap.add_argument("--fast", action="store_true", help="ask for .fastResults (relay: APPLE_FAST=1)")
    ap.add_argument("--transcript", help="write the first stream's final results (JSON lines) here")
    ap.add_argument("--max-latency", type=float, default=5.0, help="p95 (s) that counts as broken (default 5)")
    a = ap.parse_args()
    apple.FAST = a.fast
    h = health(a.url)
    print("server:", json.dumps(h), flush=True)
    if h.get("backend") != "apple":
        sys.exit("not an Apple speech server")
    audio = load_audio(a)
    print(f"\n{'streams':>7} {'finals':>6} {'lat p50':>8} {'p95':>6} {'max':>6} {'first p50':>9} {'lag max':>8} {'words':>6}  result",
          flush=True)
    shift = 0
    for n in [int(x) for x in a.levels.split(",")]:
        r = level(a.url, audio, n, a.seconds, a.lang, shift)
        shift += n   # the next level starts on the pieces this one didn't use
        broken = r["failed"] or not r["finals"] or r["lat_p95"] > a.max_latency
        print(f"{n:>7} {r['finals']:>6} {r['lat_p50']:>8.2f} {r['lat_p95']:>6.2f} {r['lat_max']:>6.2f} "
              f"{r['first_p50']:>9.2f} {r['lag_max']:>8.2f} {r['words']:>6}  "
              + (f"translate p50 {r['tr_p50']:.0f} ms  " if a.lang != "en" else "")
              + 
              f"{'BROKEN: ' + '; '.join(sorted(set(r['failed'])) or ['p95 over limit or no finals']) if broken else 'ok'}",
              flush=True)
        if n == 1:
            print("         sample finals:", r["sample"], flush=True)
            if a.transcript:
                with open(a.transcript, "w") as f:
                    for x in r["first_finals"]:
                        f.write(json.dumps(x) + "\n")
        if broken:
            break
        time.sleep(3)
    print("server after:", json.dumps(health(a.url)), flush=True)


if __name__ == "__main__":
    main()

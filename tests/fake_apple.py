#!/usr/bin/env python3
"""A fake Apple speech server for tests: the protocol of mac/apple-speech
(relay/apple.py) with deterministic answers and no models.

  python tests/fake_apple.py [--port 8098] [--latency 0.3] [--word 0.4]

It treats loud audio (RMS above -30 dBFS, in 20 ms frames) as speech. When
a stretch of speech is followed by 0.4 s of quiet (or has gone on for 4 s),
it answers --latency
seconds (of received audio) later with a final result "Sentence <n>." plus
filler words, one word per --word seconds, each timed on the speech.
While speech goes on it sends a volatile result every 0.5 s of audio, like
the Mac's: the text so far without punctuation, one time range rounded up to
whole seconds, no word times.
"""
import argparse
import json
import socketserver
import threading
import urllib.parse

import numpy as np

SR = 16000
FRAME = 320            # 20 ms
QUIET_END = 0.4        # s of quiet that ends an utterance
MAX_UTT = 4.0          # longer speech is finalized in pieces of this length
STATE = {"sessions": 0, "streams": 0, "latency": 0.3, "word": 0.4, "refuse": False, "api": 2,
         "translate_fail": False, "overloaded": False, "queries": []}
# What /health says the fake Mac has (API 2): English and Korean by
# SpeechTranscriber (and Russian), Hebrew by DictationTranscriber; Russian translation not downloaded.
CATALOG = {"speech": ["en-US", "ko-KR", "ru-RU"], "dictation": ["he-IL"], "speech_installed": ["en-US", "ko-KR"],
           "translation_to_en": {"he": "installed", "ko": "installed", "ru": "supported (not downloaded)"}}
LOCK = threading.Lock()


def words_for(n, a, b, per, final=True):
    """Words of utterance n from a to b, one per `per` seconds on a fixed grid
    (so volatile results and the final agree on the words they share):
    "Sentence <n> word word word, word ..." with a period at the end of the
    final; volatile results only have the words already over at b."""
    k = max(2, int((b - a) / per + (0.5 if final else 0)))
    out = []
    for i in range(k):
        text = "Sentence" if i == 0 else str(n) if i == 1 else ("word," if i % 4 == 3 else "word")
        out.append([text, round(a + i * per, 3), round(a + (i + 1) * per - 0.02, 3)])
    if final:
        out[-1][2] = round(b, 3)
        out[-1][0] = out[-1][0].rstrip(",") + "."
    return out


class Handler(socketserver.StreamRequestHandler):
    def reply(self, code, obj):
        body = json.dumps(obj).encode()
        self.wfile.write(f"HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n"
                         "Connection: close\r\n\r\n".encode() + body)

    def handle(self):
        line = self.rfile.readline().decode("latin-1").split()
        while self.rfile.readline().strip():
            pass
        if len(line) < 2:
            return
        method, path = line[0], line[1]
        if method == "GET" and path.startswith("/health"):
            with LOCK:
                h = {"ok": True, "backend": "apple", "api": STATE["api"], "sessions": STATE["sessions"]}
                if STATE["overloaded"]:
                    h.update(overloaded=True, overload_lag_s=15)
                return self.reply(200, dict(h, **CATALOG) if STATE["api"] >= 2 else h)
        if method != "POST" or not path.startswith("/v1/stream"):
            return self.reply(404, {"error": "not found"})
        if STATE["refuse"]:
            return self.reply(503, {"error": "busy"})
        if STATE["overloaded"]:
            return self.reply(503, {"error": "overloaded"})
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(path).query))
        STATE["queries"].append(q)
        self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n")
        self.wfile.flush()
        self.lang = q.get("locale", "en-US").split("-")[0]
        self.translate = q.get("translate")
        with LOCK:
            STATE["sessions"] += 1
            STATE["streams"] += 1
        try:
            self.stream()
        except OSError:
            pass
        finally:
            with LOCK:
                STATE["sessions"] -= 1

    def send(self, obj):
        self.wfile.write(json.dumps(obj).encode() + b"\n")
        self.wfile.flush()

    def stream(self):
        carry, frames = b"", 0
        speech_start = last_loud = None
        due = []        # (send at frame, result)
        n, next_volatile = 0, 0
        while True:
            data = self.rfile.read1(65536)
            if not data:
                return
            carry += data
            usable = len(carry) // (2 * FRAME) * 2 * FRAME
            pcm, carry = carry[:usable], carry[usable:]
            x = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
            for i in range(0, len(x), FRAME):
                f = x[i:i + FRAME]
                t = frames * FRAME / SR
                frames += 1
                if np.sqrt(np.mean(f ** 2) + 1e-12) > 10 ** (-30 / 20):
                    if speech_start is None:
                        speech_start = t
                        next_volatile = frames + 25
                    last_loud = t + FRAME / SR
                    if frames >= next_volatile:
                        next_volatile = frames + 25
                        # As the Mac sends them: the text so far, one time
                        # range in whole seconds, no word times.
                        w = words_for(n + 1, speech_start, last_loud, STATE["word"], final=False)
                        text = " ".join(x[0].rstrip(",") for x in w)
                        end = float(int(last_loud) + 1)
                        self.send({"final": False, "text": text, "words": [[text, round(speech_start, 3), end]],
                                   "start": round(speech_start, 3), "end": end})
                if speech_start is not None and (t - last_loud >= QUIET_END
                                                 or last_loud - speech_start >= MAX_UTT):
                    n += 1
                    w = words_for(n, speech_start, last_loud, STATE["word"])
                    r = {"final": True, "text": " ".join(x[0] for x in w), "lang": self.lang,
                         "start": round(speech_start, 3), "end": round(last_loud, 3), "words": w}
                    if self.translate and self.lang != "en":
                        # Source words in the source language; the English as "text".
                        r["words"] = [[f"{self.lang}{k}", a, b] for k, (_, a, b) in enumerate(w)]
                        if STATE["translate_fail"]:
                            r["text"] = " ".join(x[0] for x in r["words"])
                            r["translate_error"] = "language not installed"
                        else:
                            r["source_text"] = " ".join(x[0] for x in r["words"])
                            r["text"] = f"English sentence {n} from {self.lang}."
                            r["translate_ms"] = 40
                    due.append((frames + int(STATE["latency"] * SR / FRAME), r))
                    speech_start = None
                while due and due[0][0] <= frames:
                    self.send(due.pop(0)[1])


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def serve(port=0, latency=0.3, word=0.4):
    """Starts a fake server in a thread; returns it (server_address[1] is the port)."""
    STATE.update(latency=latency, word=word, api=2, translate_fail=False, refuse=False, overloaded=False, queries=[])
    srv = Server(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--latency", type=float, default=0.3)
    ap.add_argument("--word", type=float, default=0.4)
    a = ap.parse_args()
    STATE.update(latency=a.latency, word=a.word)
    srv = Server(("0.0.0.0", a.port), Handler)
    print(f"fake Apple speech server on :{a.port}", flush=True)
    srv.serve_forever()

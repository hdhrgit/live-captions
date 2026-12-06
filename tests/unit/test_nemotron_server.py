"""NVIDIA speech server (gpu/nemotron-speech/server.py): the Apple speech
protocol, sessions, batching and final results, with a fake engine (no
model, no torch)."""
import json
import os
import socket
import sys
import threading
import time
import asyncio

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gpu", "nemotron-speech"))
import server  # noqa: E402

import apple  # noqa: E402  (relay/apple.py: the relay's client)

SR = 16000


class FakeEngine:
    """0.1 s chunks. A loud chunk is a word ("▁w<k>" at the chunk's
    first frame); the first quiet chunk after loud ones adds "." to it."""
    prefix = 480
    step = 1600
    window = 480 + 1600 + 256
    frame_s = 0.08

    def __init__(self, delay=0.0, fail=False):
        self.delay, self.fail = delay, fail
        self.batches = []
        self.info = {"att_context_size": [70, 0], "chunk_ms": 100}

    def new_state(self):
        return {"k": 0, "loud": False}

    def run(self, states, windows):
        self.batches.append(len(states))
        if self.fail:
            raise RuntimeError("boom")
        if self.delay:
            time.sleep(self.delay)
        out = []
        for st, w in zip(states, windows):
            chunk = w[self.prefix:self.prefix + self.step]
            loud = float(np.sqrt(np.mean(chunk ** 2))) > 0.05
            if loud:
                st["k"] += 1
                out.append([(f"▁w{st['k']}", 0.0)])
            elif st["loud"]:
                out.append([(".", 0.0)])
            else:
                out.append([])
            st["loud"] = loud
        return out


def tone(sec, amp=0.3):
    t = np.arange(int(round(sec * SR))) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def quiet(sec):
    return np.zeros(int(round(sec * SR)), np.float32)


def pcm(x):
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


class Running:
    def __init__(self, engine=None, loader=None, **env):
        cfg = server.Config({"HOST": "127.0.0.1", "PORT": "0", "BATCH_WAIT_MS": "5", "FINAL_PAUSE_S": "0.5", **env})
        self.srv = server.Server(cfg, engine=engine, loader=loader)
        self.loop = asyncio.new_event_loop()
        up = threading.Event()

        def go():
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(self.srv.start())
            up.set()
            self.loop.run_forever()
        threading.Thread(target=go, daemon=True).start()
        assert up.wait(5)
        self.url = f"http://127.0.0.1:{self.srv.port}"

    def close(self):
        self.loop.call_soon_threadsafe(self.srv.stop)
        self.loop.call_soon_threadsafe(self.loop.stop)


@pytest.fixture
def run():
    made = []

    def make(*a, **k):
        r = Running(*a, **k)
        made.append(r)
        return r
    yield make
    for r in made:
        r.close()


def get(url, path):
    import urllib.request
    import urllib.error
    try:
        with urllib.request.urlopen(url + path, timeout=3) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def post_stream(r, audio, query="locale=en-US", realtime=False, piece=1600):
    """Raw client: send audio, half-close, read every JSON line to EOF.
    Returns (status line, [results])."""
    s = socket.create_connection(("127.0.0.1", r.srv.port), timeout=10)
    s.sendall(f"POST /v1/stream?{query} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n".encode())
    data = pcm(audio)
    try:   # a refused stream (503) may close before all the audio is sent
        for i in range(0, len(data), piece * 2):
            s.sendall(data[i:i + piece * 2])
            if realtime:
                time.sleep(piece / SR)
        s.shutdown(socket.SHUT_WR)
    except OSError:
        pass
    buf = b""
    while True:
        try:
            more = s.recv(65536)
        except ConnectionResetError:
            break
        if not more:
            break
        buf += more
    s.close()
    head, _, body = buf.partition(b"\r\n\r\n")
    status = head.split(b"\r\n", 1)[0].decode()
    lines = [json.loads(x) for x in body.split(b"\n") if x.strip().startswith(b"{")]
    return status, lines


# ------------------------------------------------------------ transcript ---

def test_transcript_pieces_become_words():
    tr = server.Transcript(0.08)
    tr.add([("▁Hel", 1.0), ("lo", 1.08), (",", 1.16), ("▁", 1.3), ("3", 1.3), (".", 1.38), ("5", 1.46),
            ("<unk>", 1.5), ("▁km", 1.6)])
    assert [w[0] for w in tr.words] == ["Hello,", "3.5", "km"]
    assert tr.words[0][1] == 1.0 and tr.words[0][2] == pytest.approx(1.24)
    assert tr.words[1][1:] == [1.3, pytest.approx(1.54)]


def test_transcript_sentence_needs_next_word():
    tr = server.Transcript(0.08, pause=0.5)
    tr.add([("▁Mr.", 0.0), ("▁Smith", 0.2), ("▁left", 0.4), (".", 0.5)])
    assert tr.cut(0.6) == []                        # "left." may still be "left.com": wait
    tr.add([("▁The", 0.8)])
    (done,) = tr.cut(0.9)
    assert [w[0] for w in done] == ["Mr.", "Smith", "left."]      # not cut after "Mr."
    assert [w[0] for w in tr.words] == ["The"]
    tr.add([("▁U.S.", 1.0), ("▁said", 1.2), ("?", 1.3), ("▁Yes", 1.5), ("!", 1.6), ("▁No", 1.8)])
    out = tr.cut(1.9)
    assert [" ".join(w[0] for w in u) for u in out] == ["The U.S. said?", "Yes!"]


def test_results_start_with_a_capital():
    r = server.Transcript.result([["of", 1.0, 1.2], ["Alucci", 1.2, 1.5], ["missed", 1.5, 1.8]], True)
    assert r["text"] == "Of Alucci missed" and r["words"][0] == ["Of", 1.0, 1.2]
    assert server.Transcript.result([["\u201cand", 0, 1]], False)["text"] == "\u201cand"   # first char only
    assert server.Transcript.result([["3.5", 0, 1]], True)["text"] == "3.5"
    words = [["so", 0, 1]]
    server.Transcript.result(words, True)
    assert words == [["so", 0, 1]]                 # the caller's words untouched


def test_config_defaults():
    c = server.Config({})
    assert (c.pause, c.max_sessions) == (1.2, 128)


def test_transcript_late_punctuation_dropped():
    """The model often emits an utterance's "." only once speech resumes,
    after the pause already made it final: not a final of its own."""
    tr = server.Transcript(0.08, pause=0.5)
    tr.add([("\u2581we", 0.0), ("\u2581are", 0.2)])
    assert [w[0] for w in tr.cut(1.0)[0]] == ["we", "are"]
    tr.add([(".", 2.0), ("\u2581Nor", 2.1), ("\u2581is", 2.3)])
    assert [w[0] for w in tr.words] == ["Nor", "is"]
    tr.cut(3.0)
    tr.add([(",", 3.5), ("\u2581sim", 3.6), ("ile", 3.7), ("\u2581\"", 3.8), ("\u2581...", 3.9)])
    assert [w[0] for w in tr.words] == ["simile", "\"", "..."]   # mid-utterance punctuation stays


def test_transcript_pause_and_length():
    tr = server.Transcript(0.08, pause=0.5, max_words=4, max_span=100)
    tr.add([("▁so", 0.0), ("▁then", 0.3)])
    assert tr.cut(0.8) == []                       # 0.42 s since "then" ended
    assert [w[0] for w in tr.cut(0.9)[0]] == ["so", "then"]
    tr.add([(f"▁w{i}", 1 + i * 0.1) for i in range(6)])
    (u,) = tr.cut(1.6)
    assert [w[0] for w in u] == ["w0", "w1", "w2", "w3", "w4"] and [w[0] for w in tr.words] == ["w5"]
    tr.add([("x", 1.7)])                           # the held-back word still grows
    assert tr.words[0][0] == "w5x"
    assert [w[0] for w in tr.cut(1.7, closing=True)[0]] == ["w5x"]


# ---------------------------------------------------------------- server ---

def test_health_looks_like_apple(run):
    r = run(FakeEngine())
    code, h = get(r.url, "/health")
    assert code == 200 and h["ok"] and h["backend"] == "apple" and h["engine"] == "nemotron" and h["api"] == 2
    assert h["sessions"] == 0 and h["max_sessions"] == 128 and h["chunk_ms"] == 100
    assert apple.health(r.url) is not None        # the relay accepts it
    assert h["speech"] == ["en-US"] and h["translation_to_en"] == {}
    assert apple.supports(h, "en") == (True, None)
    ok, why = apple.supports(h, "zh")              # other languages stay on the relay's speech server
    assert not ok and "no Apple recognizer for zh" in why
    assert get(r.url, "/nope")[0] == 404


def test_stream_finals_with_word_times(run):
    r = run(FakeEngine())
    audio = np.concatenate([tone(1.0), quiet(1.0), tone(0.5), quiet(1.0)])
    status, res = post_stream(r, audio)
    assert status.startswith("HTTP/1.1 200")
    finals = [x for x in res if x["final"]]
    assert [f["text"] for f in finals] == ["W1 " + " ".join(f"w{i}" for i in range(2, 11)) + ".",
                                          "W11 " + " ".join(f"w{i}" for i in range(12, 16)) + "."]
    a, b = finals
    assert a["start"] == 0.0 and a["end"] == pytest.approx(1.08)   # "." on the first quiet chunk
    assert a["words"][3] == ["w4", 0.3, 0.38]
    assert b["start"] == pytest.approx(2.0) and b["words"][-1][0] == "w15."
    vol = [x for x in res if not x["final"]]
    assert vol and vol[0]["text"] == "W1" and all(not x.get("error") for x in res)


def test_volatile_off(run):
    r = run(FakeEngine())
    _, res = post_stream(r, np.concatenate([tone(0.5), quiet(1.0)]), query="locale=en-US&volatile=0&fast=1")
    assert res and all(x["final"] for x in res)


def test_body_in_the_same_packet_as_the_head(run):
    r = run(FakeEngine())
    s = socket.create_connection(("127.0.0.1", r.srv.port), timeout=10)
    s.sendall(b"POST /v1/stream HTTP/1.1\r\nHost: x\r\n\r\n" + pcm(np.concatenate([tone(0.3), quiet(1.0)])))
    s.shutdown(socket.SHUT_WR)
    buf = b""
    while (more := s.recv(65536)):
        buf += more
    assert b'"text":"W1 w2 w3."' in buf


def test_relay_client_gets_results(run):
    """relay/apple.Stream against the server, fed in real time, like a channel."""
    r = run(FakeEngine())
    got, stop = [], threading.Event()
    st = apple.Stream(r.url, lambda res, tm, at: got.append((res, tm, at)), stop, "t").start()
    end = time.monotonic() + 5
    while not st.connected and time.monotonic() < end:
        time.sleep(0.02)
    assert st.connected
    audio = np.concatenate([tone(0.6), quiet(0.8)])
    t0 = time.monotonic()
    for i in range(0, len(audio), 320):
        assert st.feed(900000 if i == 0 else None, audio[i:i + 320])
        time.sleep(max(0.0, t0 + (i + 320) / SR - time.monotonic()))
    end = time.monotonic() + 3
    while not any(x[0]["final"] for x in got) and time.monotonic() < end:
        time.sleep(0.02)
    stop.set()
    res, tm, at = next(x for x in got if x[0]["final"])
    assert res["text"] == "W1 w2 w3 w4 w5 w6."
    assert tm.pts(res["start"]) == 900000
    lat = at - tm.wall(res["end"])
    assert 0 < lat < 1.0                     # pause 0.5 s + a chunk + scheduling


def test_busy_and_locale(run):
    r = run(FakeEngine(), MAX_SESSIONS="1")
    hold = socket.create_connection(("127.0.0.1", r.srv.port), timeout=5)
    hold.sendall(b"POST /v1/stream HTTP/1.1\r\n\r\n")
    assert hold.recv(100).startswith(b"HTTP/1.1 200")
    status, _ = post_stream(r, quiet(0.1))
    assert status.startswith("HTTP/1.1 503")
    st = apple.Stream(r.url, lambda *a: None, threading.Event(), "t")
    with pytest.raises(ConnectionError, match="503.*busy"):
        st.connect()
    assert get(r.url, "/health")[1]["refused"] == 2
    hold.close()
    status, _ = post_stream(r, quiet(0.1), query="locale=de-DE")
    assert status.startswith("HTTP/1.1 400")


def test_loading_then_ready(run):
    go = threading.Event()

    def loader():
        go.wait(5)
        return FakeEngine()
    r = run(loader=loader)
    code, h = get(r.url, "/health")
    assert code == 200 and not h["ok"] and h["loading"]
    assert apple.health(r.url) is None          # the relay won't use it yet
    status, _ = post_stream(r, quiet(0.1))
    assert status.startswith("HTTP/1.1 503")
    go.set()
    end = time.monotonic() + 3
    while not get(r.url, "/health")[1]["ok"] and time.monotonic() < end:
        time.sleep(0.02)
    _, res = post_stream(r, np.concatenate([tone(0.2), quiet(1)]))
    assert [x["text"] for x in res if x["final"]] == ["W1 w2."]


def test_load_failure_reported(run):
    def loader():
        raise RuntimeError("no CUDA")
    r = run(loader=loader)
    time.sleep(0.2)
    code, h = get(r.url, "/health")
    assert not h["ok"] and "no CUDA" in h["error"]
    status, res = post_stream(r, quiet(0.1))
    assert status.startswith("HTTP/1.1 503")


def test_streams_share_batches(run):
    eng = FakeEngine(delay=0.02)
    r = run(eng)
    out = [None] * 6

    def one(i):
        out[i] = post_stream(r, np.concatenate([quiet(0.05 * i), tone(1.0), quiet(1.0)]), realtime=True)
    ts = [threading.Thread(target=one, args=(i,)) for i in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for i, (status, res) in enumerate(out):
        finals = [x for x in res if x["final"]]
        assert len(finals) == 1 and finals[0]["text"].endswith("."), (i, res)
    assert max(eng.batches) >= 4, eng.batches
    h = get(r.url, "/health")[1]
    assert h["stream_steps"] > h["steps"] and h["batch_avg"] > 1 and h["streams_total"] == 6


def test_slow_engine_drops_old_audio_keeps_times(run):
    eng = FakeEngine(delay=0.2)           # 0.1 s chunks in 0.2 s: falls behind at half real time
    r = run(eng, MAX_BEHIND_S="0.5", FINAL_PAUSE_S="0.3")
    audio = np.concatenate([tone(0.5), quiet(2.0), tone(0.5), quiet(1.0)])
    _, lines = post_stream(r, audio, realtime=True)
    h = get(r.url, "/health")[1]
    assert h["dropped_s"] > 0.5
    finals = [x for x in lines if x["final"]]
    # what survives is still timed where it was in the audio
    words = [w for f in finals for w in f["words"]]
    assert words, lines
    for w, a, b in words:
        assert 0 <= a < 0.5 or 2.5 <= a < 3.0, (w, a, finals)


class OutOfMemoryError(RuntimeError):
    pass


def test_out_of_memory_step_is_split(run):
    """A step with too many streams for the GPU runs again in halves; no stream fails."""
    eng = FakeEngine()
    real = eng.run

    def run_small(states, windows):
        if len(states) > 2:
            eng.batches.append(-len(states))
            raise OutOfMemoryError("CUDA out of memory")
        return real(states, windows)
    eng.run = run_small
    eng.free = lambda: eng.batches.append("free")
    r = run(eng, BATCH_WAIT_MS="100")
    out = [None] * 5

    def one(i):
        out[i] = post_stream(r, np.concatenate([tone(0.5), quiet(1.0)]), realtime=True)
    ts = [threading.Thread(target=one, args=(i,)) for i in range(5)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for status, res in out:
        assert [x["text"] for x in res if x["final"]] == ["W1 w2 w3 w4 w5."], res
    assert any(isinstance(b, int) and b < -2 for b in eng.batches) and "free" in eng.batches
    h = get(r.url, "/health")[1]
    assert h["oom_splits"] >= 1 and h["errors"] == 0


def test_max_batch(run):
    eng = FakeEngine(delay=0.01)
    r = run(eng, MAX_BATCH="2", BATCH_WAIT_MS="100")
    ts = [threading.Thread(target=post_stream, args=(r, np.concatenate([tone(0.5), quiet(1.0)])),
                           kwargs={"realtime": True}) for _ in range(5)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert max(eng.batches) == 2


def test_engine_error_ends_stream(run):
    r = run(FakeEngine(fail=True))
    status, res = post_stream(r, tone(0.5))
    assert status.startswith("HTTP/1.1 200")
    assert res and "boom" in res[-1]["error"]
    assert get(r.url, "/health")[1]["errors"] >= 1

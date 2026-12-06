"""Apple speech backend (relay/apple.py, Session.apple_result): audio streamed
to a fake Apple server (tests/fake_apple.py), results mapped onto the source
PTS, cues built by the usual rules, late cues shown late, reconnects."""
import threading
import time

import numpy as np
import pytest

import apple
import cc608
import fake_apple
import relay

T = 90000
SR = 16000


def tone(sec, amp=0.3):
    t = np.arange(int(sec * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def quiet(sec):
    return np.zeros(int(sec * SR), np.float32)


def pieces(audio, n=341):
    for i in range(0, len(audio), n):
        yield audio[i:i + n]


def wait_for(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def server():
    srv = fake_apple.serve(latency=0.3, word=0.4)
    yield srv
    srv.shutdown()
    srv.server_close()


def url(srv):
    return f"http://127.0.0.1:{srv.server_address[1]}"


def feed(stream, audio, start):
    first = True
    for p in pieces(audio):
        stream.feed(start if first else None, p)
        first = False


def test_health(server):
    assert apple.health(url(server))["backend"] == "apple"
    assert apple.health("http://127.0.0.1:9") is None


def test_stream_results_map_onto_pts(server):
    got, stop = [], threading.Event()
    s = apple.Stream(url(server), lambda r, tm, at: got.append((r, tm, at)), stop, "t").start()
    try:
        assert wait_for(lambda: s.connected)
        base = 60 * T
        feed(s, np.concatenate([quiet(1.5), tone(2.0), quiet(1.5)]), base)
        assert wait_for(lambda: any(r["final"] for r, _, _ in got))
        r, tm, at = next(x for x in got if x[0]["final"])
        assert abs(r["start"] - 1.5) < 0.05 and abs(r["end"] - 3.5) < 0.05
        assert r["text"].startswith("Sentence 1")
        assert abs(tm.pts(r["start"]) - (base + 1.5 * T)) < 0.05 * T
        assert tm.wall(r["end"]) is not None and tm.wall(r["end"]) <= at
    finally:
        stop.set()


def test_timestamp_jump_reanchors(server):
    got, stop = [], threading.Event()
    s = apple.Stream(url(server), lambda r, tm, at: got.append((r, tm)), stop, "t").start()
    try:
        assert wait_for(lambda: s.connected)
        feed(s, quiet(1.0), 60 * T)
        # The source jumps 100 s ahead (a discontinuity): speech after it.
        feed(s, np.concatenate([tone(1.0), quiet(1.0)]), 161 * T)
        assert wait_for(lambda: any(r["final"] for r, _ in got))
        r, tm = next(x for x in got if x[0]["final"])
        assert abs(r["start"] - 1.0) < 0.05                       # stream time: continuous
        assert abs(tm.pts(r["start"]) - 161 * T) < 0.05 * T       # PTS: after the jump
    finally:
        stop.set()


def test_down_then_reconnects(server):
    port = server.server_address[1]
    server.shutdown()
    server.server_close()
    stop = threading.Event()
    s = apple.Stream(f"http://127.0.0.1:{port}", lambda *a: None, stop, "t").start()
    try:
        assert wait_for(lambda: s.stats["state"].startswith("down"), 3)
        assert s.feed(0, quiet(0.1)) is False     # not connected: caller uses the chunked backend
        srv2 = fake_apple.serve(port)
        try:
            assert wait_for(lambda: s.connected, 5)
            assert s.feed(None, quiet(0.1)) is True
            assert s.stats["connects"] == 1 and s.stats["errors"] >= 1
        finally:
            srv2.shutdown()
            srv2.server_close()
    finally:
        stop.set()


def channel(**kw):
    return relay.Channel(dict({"id": "t", "name": "T", "url": "http://src/x.m3u8", "language": "en",
                               "asr": "apple", "headers": {}}, **kw))


def timemap(pts0, wall0):
    tm = apple.Timemap()
    tm.anchor(0, pts0)
    for k in range(1, 200):
        tm.arrived(k * SR // 10, wall0 + k / 10)
    return tm


def test_final_becomes_sentence_cues():
    ch = channel()
    s = relay.Session(ch)
    now = time.monotonic()
    s.anchor = (now, 0)              # the output is at tick 0 now
    tm = timemap(10 * T, now - 6)    # the result's audio is 10 s ahead of the output
    words = [["The", 1.0, 1.2], ["storm", 1.2, 1.6], ["moved", 1.6, 2.0], ["east.", 2.0, 2.4],
             ["Officials", 2.8, 3.4], ["say", 3.4, 3.6], ["schools", 3.6, 4.0], ["across", 4.0, 4.2],
             ["the", 4.2, 4.3], ["county", 4.3, 4.6], ["will", 4.6, 4.7], ["stay", 4.7, 4.9],
             ["closed", 4.9, 5.2], ["through", 5.2, 5.4], ["the", 5.4, 5.5], ["weekend.", 5.5, 5.9]]
    text = " ".join(w[0] for w in words)
    s.apple_result({"final": True, "text": text, "start": 1.0, "end": 5.9, "words": words}, tm, now + 0.8)
    cues = list(ch.vtt_tracks["main"])
    assert [c[2].replace("\n", " ") for c in cues] == [
        "The storm moved east.", "Officials say schools across the county will stay closed through the weekend."]
    assert abs(cues[0][0] - (10 + 1.0) * T) < 0.05 * T      # on the first word
    assert abs(cues[1][0] - (10 + 2.8) * T) < 0.05 * T      # the second sentence on its first word
    for a, b, t in cues:
        assert all(len(line) <= 42 for line in t.split("\n")) and len(t.split("\n")) <= 2
        assert (b - a) / T <= cc608.MAX_SHOW + 0.01
        assert b <= (10 + 5.9 + 1.0) * T + 1      # cleared in the silence after the speech
    assert s.stats["apple_finals"] == 1 and s.stats["captions"] == 2
    assert s.stats.get("apple_late_cues", 0) == 0
    assert abs(s.stats["apple_latency_last_s"] - 0.9) < 0.15   # speech end (arrived) -> result


def test_late_final_is_shown_late():
    ch = channel()
    s = relay.Session(ch)
    now = time.monotonic()
    s.anchor = (now, 100 * T)        # the output is at 100 s now
    tm = timemap(95 * T, now - 12)   # the result's speech went out ~4 s ago
    s.apple_result({"final": True, "text": "Late words here.", "start": 1.0, "end": 2.0}, tm, now)
    (a, b, text), = ch.vtt_tracks["main"]
    assert a >= 100 * T + relay.APPLE_MARGIN * T - 0.1 * T
    assert (b - a) / T >= cc608.MIN_SHOW - 0.01
    assert s.stats["apple_late_cues"] == 1 and 3 < s.stats["apple_late_s_sum"] < 5


def test_volatile_and_empty_results_make_no_cues():
    ch = channel()
    s = relay.Session(ch)
    s.anchor = (time.monotonic(), 0)
    tm = timemap(10 * T, time.monotonic())
    s.apple_result({"final": False, "text": "The storm", "start": 1.0, "end": 1.6}, tm, time.monotonic())
    s.apple_result({"final": True, "text": "  ", "start": 1.0, "end": 1.6}, tm, time.monotonic())
    assert not ch.vtt_tracks["main"] and s.stats["apple_volatile"] == 1


def test_setup_falls_back_when_unreachable(monkeypatch):
    monkeypatch.setattr(apple, "APPLE_URL", "http://127.0.0.1:9")
    s = relay.Session(channel())
    s.setup_apple()
    assert s.apple is None and s.delay == relay.DELAY and "not answering" in s.stats["apple"]


def test_setup_other_languages(server, monkeypatch):
    """Korean and Hebrew (recognizer + translation on the Mac): streamed with
    translate=en. Russian (translation not downloaded), Arabic (no
    recognizer) and an unknown language: the chunked backend."""
    monkeypatch.setattr(apple, "APPLE_URL", url(server))
    for lang, used in (("ko", True), ("he", True), ("ru", False), ("ar", False), ("auto", False)):
        ch = channel(language="en" if lang == "auto" else lang)
        s = relay.Session(ch)
        ch.cfg["language"], s.language = lang, None   # "auto" with nothing detected yet
        s.setup_apple()
        try:
            assert (s.apple is not None) == used, (lang, s.stats.get("apple"))
            assert s.delay == ((relay.APPLE_DELAY_TRANSLATED if lang != "en" else relay.APPLE_DELAY) if used
                               else relay.DELAY)
            if lang == "ru":
                assert "Translation Languages" in s.stats["apple"]
            if used:
                assert wait_for(lambda: s.apple.connected)
                assert wait_for(lambda: fake_apple.STATE["queries"]
                                and fake_apple.STATE["queries"][-1].get("locale") == lang)
                assert fake_apple.STATE["queries"][-1].get("translate") == "en"
        finally:
            s.stop.set()


def test_api1_server_is_english_only(server, monkeypatch):
    monkeypatch.setattr(apple, "APPLE_URL", url(server))
    fake_apple.STATE["api"] = 1
    s = relay.Session(channel(language="ko"))
    s.setup_apple()
    assert s.apple is None and "API 1" in s.stats["apple"]
    s = relay.Session(channel(language="en"))
    s.setup_apple()
    try:
        assert s.apple is not None
    finally:
        s.stop.set()


def test_overloaded_server_falls_back(server, monkeypatch):
    """A server whose /health says overloaded is not used: the session runs on
    the chunked backend with the normal delay, and no stream is opened."""
    monkeypatch.setattr(apple, "APPLE_URL", url(server))
    fake_apple.STATE["overloaded"] = True
    for lang in ("en", "ko"):
        s = relay.Session(channel(language=lang))
        s.setup_apple()
        try:
            assert s.apple is None and "overloaded" in s.stats["apple"], s.stats.get("apple")
            assert s.delay == relay.DELAY
        finally:
            s.stop.set()
    assert not fake_apple.STATE["queries"]
    assert not apple.supports({"overloaded": True, "overload_lag_s": 15, "sessions": 300}, "en")[0]


def test_supports():
    h = dict(fake_apple.CATALOG, api=2)
    assert apple.supports(h, "en") == (True, None)
    assert apple.supports(h, "he") == (True, None)
    assert not apple.supports(h, "ru")[0] and "not downloaded" in apple.supports(h, "ru")[1]
    assert not apple.supports(h, "ar")[0]
    assert not apple.supports({"api": 1}, "he")[0]


def run_session(monkeypatch, server, lang):
    """Audio through a session's ASR thread to the fake server; returns
    (session, channel) once two finals came back."""
    monkeypatch.setattr(apple, "APPLE_URL", url(server))
    ch = channel(language=lang)
    s = relay.Session(ch)
    s.setup_apple()
    assert s.apple is not None and s.delay == (relay.APPLE_DELAY if lang == "en" else relay.APPLE_DELAY_TRANSLATED)
    assert wait_for(lambda: s.apple.connected)
    s.chunks = []
    monkeypatch.setattr(s, "caption", lambda audio, start: s.chunks.append(start))
    base = 60 * T
    s.anchor = (time.monotonic() + 10, base)   # output starts at base 10 s from now
    threading.Thread(target=s.asr_loop, daemon=True).start()
    audio = np.concatenate([quiet(1.0), tone(2.5), quiet(0.8), tone(1.5), quiet(1.0)])
    for i, p in enumerate(pieces(audio)):
        s.audioq.put((base if i == 0 else None, p))
    assert wait_for(lambda: s.stats.get("apple_finals", 0) + s.stats["dropped"].get("apple_untranslated", 0) == 2)
    return s, ch


def test_hebrew_translated_cues(server, monkeypatch):
    """A Hebrew channel: English text on the speech's time, the translation
    time in the stats, nothing chunked."""
    s, ch = run_session(monkeypatch, server, "he")
    try:
        cues = list(ch.vtt_tracks["main"])
        assert [c[2] for c in cues] == ["English sentence 1 from he.", "English sentence 2 from he."]
        assert abs(cues[0][0] - (60 + 1.0) * T) < 0.1 * T
        assert abs(cues[1][0] - (60 + 4.3) * T) < 0.1 * T
        assert not s.chunks
        assert s.stats["apple_translate_count"] == 2 and s.stats["apple_translate_ms_last"] == 40
    finally:
        s.stop.set()


def test_untranslated_result_is_dropped(server, monkeypatch):
    """No Hebrew on the English track when the Mac couldn't translate."""
    fake_apple.STATE["translate_fail"] = True
    s, ch = run_session(monkeypatch, server, "he")
    try:
        assert not ch.vtt_tracks["main"]
        assert s.stats["dropped"] == {"apple_untranslated": 2}
        assert "not installed" in s.stats["apple_last_error"]
    finally:
        s.stop.set()


def test_session_streams_audio_to_cues(server, monkeypatch):
    """The whole relay side: audio through the session's ASR thread to the
    fake server, results back as cues in the WebVTT track, no chunks sent to
    the chunked backend, and the latency stats filled in (finals only)."""
    monkeypatch.setattr(relay, "APPLE_EARLY", False)
    monkeypatch.setattr(apple, "APPLE_URL", url(server))
    ch = channel()
    s = relay.Session(ch)
    s.setup_apple()
    try:
        assert s.apple is not None and s.delay == relay.APPLE_DELAY
        assert wait_for(lambda: s.apple.connected)
        chunks = []
        monkeypatch.setattr(s, "caption", lambda audio, start: chunks.append(start))
        base = 60 * T
        s.anchor = (time.monotonic() + 10, base)   # output starts at base 10 s from now
        threading.Thread(target=s.asr_loop, daemon=True).start()
        audio = np.concatenate([quiet(1.0), tone(2.5), quiet(0.8), tone(1.5), quiet(1.0)])
        for i, p in enumerate(pieces(audio)):
            s.audioq.put((base if i == 0 else None, p))
        assert wait_for(lambda: s.stats.get("apple_finals", 0) == 2)
        cues = list(ch.vtt_tracks["main"])
        assert [c[2].split()[0:2] for c in cues] == [["Sentence", "1"], ["Sentence", "2"]]
        assert abs(cues[0][0] - (base + 1.0 * T)) < 0.1 * T
        assert abs(cues[1][0] - (base + 4.3 * T)) < 0.1 * T
        assert not chunks
        assert s.stats["apple_latency_count"] == 2 and s.stats["apple_e2e_count"] == 2
        assert s.stats["apple"]["state"] == "connected"
    finally:
        s.stop.set()


def test_metrics_show_apple_latency(monkeypatch):
    import os

    class W:
        proc = type("P", (), {"pid": os.getpid()})

        def alive(self):
            return True

        def status(self):
            return {"number": "8505", "clients": 1, "session": {
                "apple": {"state": "connected", "connects": 2, "dropped_s": 0.0},
                "apple_finals": 7, "apple_latency_last_s": 0.9, "apple_latency_sum": 7.7,
                "apple_latency_count": 7, "apple_e2e_sum": 40.0, "apple_e2e_count": 7, "apple_late_cues": 1}}

    monkeypatch.setattr(relay, "workers", {"c": W()})
    m = relay.metrics()
    assert 'relay_channel_apple_up{channel="8505"} 1' in m
    assert 'relay_channel_apple_reconnects_total{channel="8505"} 1' in m
    assert 'relay_channel_apple_latency_seconds_sum{channel="8505"} 7.7' in m
    assert 'relay_channel_apple_e2e_seconds_count{channel="8505"} 7' in m
    assert 'relay_channel_apple_late_cues_total{channel="8505"} 1' in m


def test_piece_times_ignore_token_split():
    words = [["Hello", 0.0, 0.4], [",", 0.4, 0.4], ["world", 0.5, 0.9], [".", 0.9, 0.9],
             ["Next", 1.5, 1.8], ["one.", 1.8, 2.2]]
    assert apple.piece_times(["Hello, world.", "Next one."], words) == [(0.0, 0.9), (1.5, 2.2)]
    assert apple.piece_times(["x"], []) is None


def test_silence_keeps_the_connection(server, monkeypatch):
    """No results for longer than the socket timeout (a quiet stretch) is not
    a dropped server: the stream stays on its first connection."""
    monkeypatch.setattr(apple, "IO_TIMEOUT", 0.3)
    got, stop = [], threading.Event()
    s = apple.Stream(url(server), lambda r, tm, at: got.append(r), stop, "t").start()
    try:
        assert wait_for(lambda: s.connected)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.5:
            s.feed(None if got or time.monotonic() - t0 > 0.05 else 0, quiet(0.02))
            time.sleep(0.02)
        feed(s, np.concatenate([tone(1.0), quiet(1.0)]), None)
        assert wait_for(lambda: any(r["final"] for r in got))
        assert s.stats["connects"] == 1 and s.stats["errors"] == 0
    finally:
        stop.set()


def test_stale_final_is_dropped():
    ch = channel()
    s = relay.Session(ch)
    now = time.monotonic()
    s.anchor = (now, 100 * T)
    tm = timemap(80 * T, now - 12)   # its speech went out ~19 s ago
    s.apple_result({"final": True, "text": "Old news.", "start": 1.0, "end": 2.0}, tm, now)
    assert not ch.vtt_tracks["main"] and s.stats["dropped"] == {"apple_stale": 1}


def test_timemap_read_while_written():
    """The reader thread maps results while the ASR thread keeps feeding
    (seen against the real server: "deque mutated during iteration")."""
    tm = apple.Timemap()
    tm.anchor(0, 0)
    stop = threading.Event()

    def write():
        k = 0
        while not stop.is_set():
            k += 1
            tm.arrived(k * 320, k * 0.02)
            if k % 50 == 0:
                tm.anchor(k * 320, k * 1800)
    t = threading.Thread(target=write, daemon=True)
    t.start()
    try:
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            tm.wall(0.5)
            tm.pts(0.5)
    finally:
        stop.set()
        t.join()
    assert tm.wall(10 ** 6) is not None and tm.pts(0.0) is not None


def test_early_clauses_before_the_final(server, monkeypatch):
    """A 6 s utterance: its settled clauses are shown while it is still
    going on (volatile results), the final adds only the rest, and no word
    is shown twice."""
    monkeypatch.setattr(relay, "APPLE_EARLY", True)
    monkeypatch.setattr(apple, "APPLE_URL", url(server))
    monkeypatch.setattr(fake_apple, "MAX_UTT", 30.0)
    ch = channel()
    s = relay.Session(ch)
    s.setup_apple()
    try:
        assert wait_for(lambda: s.apple.connected)
        base = 60 * T
        s.anchor = (time.monotonic() + 10, base)
        threading.Thread(target=s.asr_loop, daemon=True).start()
        audio = np.concatenate([quiet(0.5), tone(6.0), quiet(1.0)])
        for i, p in enumerate(pieces(audio)):
            s.audioq.put((base if i == 0 else None, p))
        assert wait_for(lambda: s.stats.get("apple_finals", 0) == 1)
        cues = [c[2].replace("\n", " ") for c in ch.vtt_tracks["main"]]
        assert s.stats["apple_early_cues"] >= 1 and len(cues) >= 2, cues
        assert cues[0].startswith("Sentence 1 word")
        words = " ".join(cues).split()
        assert words[:2] == ["Sentence", "1"] and words[-1].endswith(".")
        assert len(words) == 15, cues      # 6 s at 0.4 s per word, each once
        starts = [c[0] for c in ch.vtt_tracks["main"]]
        assert starts == sorted(starts)
    finally:
        s.stop.set()


def test_apple_session_has_a_start_buffer(server, monkeypatch):
    """An Apple session releases APPLE_BURST seconds at once on tune (the
    player's start buffer); a session on the chunked backend keeps BURST."""
    monkeypatch.setattr(apple, "APPLE_URL", url(server))
    s = relay.Session(channel())
    s.setup_apple()
    try:
        assert s.apple is not None and s.burst == relay.APPLE_BURST and s.delay == relay.APPLE_DELAY
    finally:
        s.stop.set()
    monkeypatch.setattr(apple, "APPLE_URL", "http://127.0.0.1:9")
    s = relay.Session(channel())
    s.setup_apple()
    assert s.apple is None and s.burst == relay.BURST


def test_translated_streams_ask_for_finalize(server, monkeypatch):
    monkeypatch.setattr(apple, "APPLE_URL", url(server))
    s = relay.Session(channel(language="ko"))
    s.setup_apple()
    try:
        assert wait_for(lambda: fake_apple.STATE["queries"])
        q = fake_apple.STATE["queries"][-1]
        assert q["translate"] == "en" and float(q["finalize"]) == apple.FINALIZE
    finally:
        s.stop.set()
    s = relay.Session(channel())
    s.setup_apple()
    try:
        assert wait_for(lambda: len(fake_apple.STATE["queries"]) == 2)
        assert "finalize" not in fake_apple.STATE["queries"][-1]
    finally:
        s.stop.set()


def test_looping_translation_is_cut():
    loop = ("There is something that can be felt less, the atmosphere is less, the sense is less, the sense is less, "
            "the atmosphere is less, the sense is less, the sense, the sense, the")
    assert apple.drop_repeats(loop) == "There is something that can be felt less, the atmosphere is less, the sense is less"
    ok = "Officials say schools will close, and parents should check the website."
    assert apple.drop_repeats(ok) == ok

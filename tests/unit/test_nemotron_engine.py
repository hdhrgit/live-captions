"""NeMo engine (gpu/nemotron-speech/engine.py) with a tiny fake NeMo model
on the CPU: chunked mel features match whole-file ones, per-stream caches
and decoder state survive batching, greedy RNNT timing. Needs torch (not in
the relay's test image: skipped there)."""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gpu", "nemotron-speech"))
import engine  # noqa: E402

SR = 16000
HOP, NFFT = 160, 512
CHUNK, PRE, SUB = 8, 3, 2
BLANK = 3
VOCAB = ["<unk>", "▁hi", "."]


class Obj:
    def __init__(self, **k):
        self.__dict__.update(k)


class Pre(torch.nn.Module):
    """Mean |x| over each centered n_fft window (zero padded): one feature."""
    def __init__(self):
        super().__init__()
        self.featurizer = Obj(hop_length=HOP, n_fft=NFFT, nfilt=1, dither=1.0, pad_to=16, normalize="NA")

    def forward(self, input_signal, length):
        x = torch.nn.functional.pad(input_signal.abs(), (NFFT // 2, NFFT // 2))
        frames = x.unfold(-1, NFFT, HOP).mean(-1)            # [B, T]
        t = input_signal.shape[1] // HOP + 1
        return frames[:, None, :t], torch.full((x.shape[0],), t)


class Enc:
    subsampling_factor = SUB

    def __init__(self):
        self.streaming_cfg = Obj(chunk_size=[CHUNK - 1, CHUNK], shift_size=[CHUNK - 1, CHUNK],
                                 pre_encode_cache_size=[0, PRE], drop_extra_pre_encoded=1)
        self.seen = []        # per call: the new frames of each row

    def set_default_att_context_size(self, att):
        self.att = att

    def setup_streaming_params(self):
        pass

    def get_initial_cache_state(self, batch_size=1, device=None, **_):
        return (torch.zeros(1, batch_size, 1, 1), torch.zeros(1, batch_size, 1, 1),
                torch.zeros(batch_size, dtype=torch.long))

    def cache_aware_stream_step(self, processed_signal, processed_signal_length, cache_last_channel,
                                cache_last_time, cache_last_channel_len, keep_all_outputs, drop_extra_pre_encoded):
        assert processed_signal.shape[-1] == PRE + CHUNK and drop_extra_pre_encoded == 1
        assert not keep_all_outputs
        new = processed_signal[:, :, PRE:]
        self.seen.append(new.clone())
        b = new.shape[0]
        enc = new.reshape(b, 1, CHUNK // SUB, SUB).mean(-1)   # [B, D=1, T]
        return (enc, torch.full((b,), CHUNK // SUB), cache_last_channel + 1,
                cache_last_time + processed_signal[:, :, :PRE].sum(dim=(1, 2)).view(1, b, 1, 1),
                cache_last_channel_len + 1)


class Dec:
    blank_idx = BLANK

    def predict(self, y, state, add_sos=False, batch_size=None):
        if y is None:
            return torch.zeros(batch_size, 1, 1), (torch.zeros(1, batch_size, 1), torch.zeros(1, batch_size, 1))
        assert int(y.max()) < BLANK        # never the blank
        return y.float().view(-1, 1, 1), (state[0] + 1, state[1])


class Joint:
    """Loud frame after anything but "hi": hi; quiet frame after "hi": "."."""
    def joint(self, f, g):
        loud = f[:, 0, 0] > 0.05
        last = g[:, 0, 0]
        k = torch.full_like(last, BLANK, dtype=torch.long)
        k[loud & (last != 1)] = 1
        k[~loud & (last == 1)] = 2
        return torch.nn.functional.one_hot(k, BLANK + 1).float()[:, None, None, :]


class Tok:
    def ids_to_tokens(self, ids):
        return [VOCAB[i] for i in ids]


class FakeModel:
    def __init__(self):
        self.preprocessor = Pre()
        self.encoder = Enc()
        self.decoder = Dec()
        self.joint = Joint()
        self.tokenizer = Tok()
        self.cfg = Obj(preprocessor=Obj(features=1), encoder={"subsampling_factor": SUB})

    def eval(self):
        return self


def tone(sec, amp=0.3):
    t = np.arange(int(round(sec * SR))) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def quiet(sec):
    return np.zeros(int(round(sec * SR)), np.float32)


def make():
    return engine.NemoEngine(FakeModel(), (70, 6), device="cpu")


class Feed:
    """What server.Session does with the audio: prefix zeros, a window per step."""
    def __init__(self, e, audio):
        self.e, self.buf, self.t, self.out = e, np.concatenate([np.zeros(e.prefix, np.float32), audio]), 0.0, []
        self.state = e.new_state()

    def ready(self):
        return len(self.buf) >= self.e.window

    def done(self, pieces):
        self.out += [(p, round(self.t + off, 3)) for p, off in pieces]
        self.buf = self.buf[self.e.step:]
        self.t += self.e.step / SR


def run_all(e, feeds, together=True):
    while any(f.ready() for f in feeds):
        ready = [f for f in feeds if f.ready()]
        groups = [ready] if together else [[f] for f in ready]
        for g in groups:
            res = e.run([f.state for f in g], np.stack([f.buf[:e.window] for f in g]))
            for f, r in zip(g, res):
                f.done(r)


def test_geometry_and_settings():
    e = make()
    m = e.m
    assert m.encoder.att == [70, 6]
    assert m.preprocessor.featurizer.dither == 0.0 and m.preprocessor.featurizer.pad_to == 0
    assert (e.chunk, e.shift, e.pre_frames, e.drop) == (CHUNK, CHUNK, PRE, 1)
    assert e.step == CHUNK * HOP and e.frame_s == pytest.approx(SUB * HOP / SR)
    assert e.window == e.prefix + (CHUNK - 1) * HOP + NFFT // 2 + 1
    assert e.vocab == VOCAB


def test_chunk_features_match_whole_file():
    e = make()
    rng = np.random.default_rng(1)
    audio = (rng.standard_normal(SR) * 0.1).astype(np.float32)
    f = Feed(e, audio)
    e.m.encoder.seen.clear()
    run_all(e, [f])
    got = torch.cat([s[0] for s in e.m.encoder.seen], -1)[0]
    whole, _ = e.m.preprocessor(input_signal=torch.from_numpy(audio)[None], length=None)
    n = got.shape[-1]
    assert n >= len(audio) // HOP - CHUNK - 3
    assert torch.allclose(got, whole[0, 0, :n], atol=1e-6)


def test_tokens_timed_and_state_carried_across_chunks():
    e = make()
    f = Feed(e, np.concatenate([quiet(0.5), tone(0.7), quiet(0.6)]))
    run_all(e, [f])
    assert [p for p, _ in f.out] == ["▁hi", "."]          # one "hi" though the tone spans 9 chunks
    (hi, t1), (dot, t2) = f.out
    assert 0.46 <= t1 <= 0.5 and 1.2 <= t2 <= 1.24


def test_batched_equals_one_by_one():
    audios = [np.concatenate([quiet(0.1 * i), tone(0.3), quiet(0.4), tone(0.2), quiet(0.5)]) for i in range(5)]
    e = make()
    alone = [Feed(e, a) for a in audios]
    run_all(e, alone, together=False)
    e2 = make()
    batched = [Feed(e2, a) for a in audios]
    run_all(e2, batched, together=True)
    for a, b in zip(alone, batched):
        assert a.out == b.out and len(a.out) == 4
        for k in ("clc", "clt", "cll", "pre", "g"):
            assert torch.equal(getattr(a.state, k), getattr(b.state, k)), k
        assert all(torch.equal(x, y) for x, y in zip(a.state.dec, b.state.dec))
    # each stream's caches are its own: steps counted per stream
    assert [int(f.state.clc.item()) for f in batched] == [int(f.state.cll.item()) for f in batched]
    assert len({int(f.state.clc.item()) for f in batched}) > 1


def test_streams_joining_mid_way():
    """A stream that starts while others are half through gets fresh state."""
    e = make()
    a = Feed(e, np.concatenate([tone(0.3), quiet(1.0)]))
    for _ in range(4):
        a.done(e.run([a.state], np.stack([a.buf[:e.window]]))[0])
    b = Feed(e, np.concatenate([tone(0.3), quiet(0.5)]))
    run_all(e, [a, b])
    assert [p for p, _ in b.out] == ["▁hi", "."]

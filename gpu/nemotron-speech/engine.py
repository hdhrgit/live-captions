"""NeMo cache-aware streaming for server.py: many streams, one model.

Each stream keeps its own encoder caches, the last mel frames before its
next chunk (pre-encode cache) and its RNNT prediction-network output and
state. run() stacks those of every stream given into one batch, computes
mel features, runs encoder.cache_aware_stream_step and a greedy RNNT
decode over the new encoder frames, and splits the caches back out.

Mel features are computed per chunk from a window of audio that starts
`prefix` samples before the chunk's first frame and ends n_fft/2 after its
last, so the frames are the ones the whole-file preprocessor would give
(centered STFT): frame j of the stream is centered on sample j*hop.

The engine is model-agnostic enough to be tested with a small fake model
on the CPU (tests/unit/test_nemotron_engine.py)."""
import logging
import math
import os

import numpy as np

log = logging.getLogger("nemotron.engine")
SR = 16000
MODEL = "nvidia/nemotron-speech-streaming-en-0.6b"


def att_context_from_env(env=None):
    e = os.environ if env is None else env
    if e.get("NEMOTRON_ATT_CONTEXT"):
        left, right = (int(x) for x in e["NEMOTRON_ATT_CONTEXT"].replace("[", "").replace("]", "").split(","))
        return [left, right]
    ms = int(e.get("NEMOTRON_CHUNK_MS", "560"))
    if ms % 80 or ms < 80:
        raise ValueError(f"NEMOTRON_CHUNK_MS={ms}: must be a multiple of 80 (80, 160, 560 or 1120)")
    return [70, ms // 80 - 1]


def from_env():
    import torch
    import nemo.collections.asr as nemo_asr

    name = os.environ.get("NEMOTRON_MODEL", MODEL)
    device = os.environ.get("NEMOTRON_DEVICE", "cuda")
    amp = os.environ.get("NEMOTRON_AMP", "bf16")
    if amp == "fp32":
        amp = ""
    if amp == "bf16" and device == "cuda" and not torch.cuda.is_bf16_supported():
        log.warning("this GPU has no bf16: running in fp32")
        amp = ""
    att = att_context_from_env()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available to torch (driver? LD_LIBRARY_PATH? see run.sh)")
    log.info("loading %s on %s (torch %s, att_context_size %s)", name, device, torch.__version__, att)
    if os.path.exists(name):
        model = nemo_asr.models.ASRModel.restore_from(name, map_location=torch.device(device))
    else:
        model = nemo_asr.models.ASRModel.from_pretrained(model_name=name, map_location=torch.device(device))
    eng = NemoEngine(model, att, device=device, amp=amp)
    eng.info["model"] = os.path.basename(name)
    if device == "cuda":
        eng.info["gpu"] = torch.cuda.get_device_name(0)
    return eng


class StreamState:
    __slots__ = ("clc", "clt", "cll", "pre", "g", "dec")

    def __init__(self, clc, clt, cll, pre, g, dec):
        self.clc, self.clt, self.cll, self.pre, self.g, self.dec = clc, clt, cll, pre, g, dec


def _cat_state(states, dim=1):
    """Decoder states (tensor or tuple/list of tensors, batch on dim 1) -> one batch."""
    import torch
    first = states[0]
    if first is None:
        return None
    if isinstance(first, (tuple, list)):
        return type(first)(torch.cat([s[i] for s in states], dim) for i in range(len(first)))
    return torch.cat(states, dim)


def _split_state(state, i, dim=1):
    if state is None:
        return None
    if isinstance(state, (tuple, list)):
        return type(state)(x.narrow(dim, i, 1).clone() for x in state)
    return state.narrow(dim, i, 1).clone()


def _where_state(mask, new, old):
    """Per batch row (dim 1): new where mask else old."""
    import torch
    if isinstance(new, (tuple, list)):
        return type(new)(_where_state(mask, n, o) for n, o in zip(new, old))
    shape = [1] * new.dim()
    shape[1] = -1
    return torch.where(mask.view(shape), new, old)


class NemoEngine:
    def __init__(self, model, att_context=(70, 6), device="cuda", amp="", max_symbols=10):
        import torch
        self.torch = torch
        self.m = model
        self.device = torch.device(device)
        self.amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
        self.max_symbols = max_symbols
        model.eval()
        enc = model.encoder
        if hasattr(enc, "set_default_att_context_size"):
            enc.set_default_att_context_size(list(att_context))
        enc.setup_streaming_params()
        cfg = enc.streaming_cfg

        def last(x):
            return x[-1] if isinstance(x, (list, tuple)) else x
        self.chunk = int(last(cfg.chunk_size))          # mel frames per chunk (after the first)
        self.shift = int(last(cfg.shift_size))
        self.pre_frames = int(last(cfg.pre_encode_cache_size))
        self.drop = int(cfg.drop_extra_pre_encoded or 0)
        fz = model.preprocessor.featurizer
        for k, v in (("dither", 0.0), ("pad_to", 0)):
            if hasattr(fz, k):
                setattr(fz, k, v)
        self.hop = int(fz.hop_length)
        self.n_fft = int(fz.n_fft)
        self.nfeat = int(getattr(fz, "nfilt", None) or model.cfg.preprocessor.features)
        norm = getattr(fz, "normalize", None)
        if norm not in (None, "NA", "None", ""):
            log.warning("preprocessor normalize=%s: chunked features won't match whole-file ones", norm)
        half = self.n_fft // 2
        self.ctx = math.ceil(half / self.hop) + 1      # frames of audio context before the chunk
        self.prefix = self.ctx * self.hop
        self.window = (self.ctx + self.chunk - 1) * self.hop + half + 1
        self.step = self.shift * self.hop
        sub = int(getattr(enc, "subsampling_factor", 0) or model.cfg.encoder.get("subsampling_factor", 8))
        self.frame_s = sub * self.hop / SR
        self.blank = int(model.decoder.blank_idx)
        tok = model.tokenizer
        self.vocab = [tok.ids_to_tokens([i])[0] for i in range(self.blank)]
        self.info = {"att_context_size": list(att_context), "chunk_ms": round(self.shift * self.hop / SR * 1000),
                     "chunk_frames": self.chunk, "pre_encode_frames": self.pre_frames,
                     "frame_ms": round(self.frame_s * 1000), "amp": amp or "fp32", "device": str(self.device)}
        log.info("streaming: chunk %d mel frames, shift %d, pre-encode cache %d, drop %d, window %d samples",
                 self.chunk, self.shift, self.pre_frames, self.drop, self.window)
        self.warm()

    def warm(self):
        st = [self.new_state() for _ in range(2)]
        self.run(st, np.zeros((2, self.window), np.float32))

    def free(self):
        """After running out of memory: give cached blocks back."""
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()

    def memory(self):
        if self.device.type != "cuda":
            return {}
        t = self.torch.cuda
        return {"gpu_mem_mb": round(t.memory_allocated() / 2 ** 20), "gpu_mem_peak_mb": round(t.max_memory_allocated() / 2 ** 20)}

    def new_state(self):
        torch = self.torch
        with torch.inference_mode():
            clc, clt, cll = self.m.encoder.get_initial_cache_state(batch_size=1, device=self.device)
            pre = torch.zeros(1, self.nfeat, self.pre_frames, device=self.device)
            g, dec = self.m.decoder.predict(None, None, add_sos=False, batch_size=1)
        return StreamState(clc, clt, cll, pre, g, dec)

    def run(self, states, windows):
        """states: StreamState per stream; windows: float32 [B, window].
        Returns per stream [(piece, seconds after the chunk's first frame)]."""
        torch = self.torch
        b = len(states)
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(windows)).to(self.device)
            feats, _ = self.m.preprocessor(input_signal=x, length=torch.full((b,), x.shape[1], device=self.device))
            if feats.shape[-1] < self.ctx + self.chunk:
                raise RuntimeError(f"preprocessor gave {feats.shape[-1]} frames, need {self.ctx + self.chunk}")
            new = feats[:, :, self.ctx:self.ctx + self.chunk]
            sig = torch.cat([torch.cat([s.pre for s in states], 0), new], -1)
            clc = torch.cat([s.clc for s in states], 1)
            clt = torch.cat([s.clt for s in states], 1)
            cll = torch.cat([s.cll for s in states], 0)
            ctx = torch.autocast(self.device.type, dtype=self.amp) if self.amp else _nullctx()
            with ctx:
                out = self.m.encoder.cache_aware_stream_step(
                    processed_signal=sig, processed_signal_length=torch.full((b,), sig.shape[-1], device=self.device),
                    cache_last_channel=clc, cache_last_time=clt, cache_last_channel_len=cll,
                    keep_all_outputs=False, drop_extra_pre_encoded=self.drop)
                enc, enc_len, clc, clt, cll = out[:5]
                g = torch.cat([s.g for s in states], 0)
                dec = _cat_state([s.dec for s in states])
                emitted, g, dec = self.greedy(enc.transpose(1, 2), enc_len, g, dec)
            keep = sig[:, :, -self.pre_frames:] if self.pre_frames else sig[:, :, :0]
            for i, s in enumerate(states):
                s.clc = clc.narrow(1, i, 1).clone()
                s.clt = clt.narrow(1, i, 1).clone()
                s.cll = cll.narrow(0, i, 1).clone()
                s.pre = keep[i:i + 1].clone()
                s.g = g[i:i + 1].clone()
                s.dec = _split_state(dec, i)
        return [[(self.vocab[k] if k < len(self.vocab) else "", t * self.frame_s) for k, t in row]
                for row in emitted]

    def greedy(self, f, f_len, g, dec):
        """Batched greedy RNNT over encoder frames f [B, T, D] from the
        streams' prediction outputs g [B, 1, H] / states dec. Returns
        ([[(token, frame)]] per stream, g, dec)."""
        torch = self.torch
        b, t_max = f.shape[0], f.shape[1]
        out = [[] for _ in range(b)]
        joint, decoder = self.m.joint, self.m.decoder
        for t in range(t_max):
            ft = f[:, t:t + 1, :]
            live = t < f_len.to(f.device) if f_len is not None else torch.ones(b, dtype=torch.bool, device=f.device)
            for _ in range(self.max_symbols):
                logits = joint.joint(ft, g)            # [B, 1, 1, V+1]
                k = logits.reshape(b, -1).argmax(-1)
                emit = live & (k != self.blank)
                if not bool(emit.any()):
                    break
                for i in emit.nonzero().flatten().tolist():
                    out[i].append((int(k[i]), t))
                # rows that didn't emit get label 0 (blank may be outside the embedding); discarded below
                g2, dec2 = decoder.predict(torch.where(emit, k, 0).view(b, 1), dec, add_sos=False, batch_size=b)
                g = torch.where(emit.view(b, 1, 1), g2.to(g.dtype), g)
                dec = _where_state(emit, dec2, dec) if dec is not None else dec2
                live = emit
        return out, g, dec


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

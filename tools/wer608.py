#!/usr/bin/env python3
"""Recognized text vs the broadcaster's own CEA-608 captions.

  python tools/wer608.py extract rec.ts out_prefix
      -> out_prefix.wav (16 kHz mono) and out_prefix.608.txt (CC1 text, in order)
  python tools/wer608.py score out_prefix.608.txt hyp.jsonl [hyp2.jsonl ...]
      hyp: final results as JSON lines ("text"), e.g. bench/apple_bench.py --transcript

The broadcaster's captions are no ground truth: live ones lag, paraphrase
and drop words. Both are lowercased, punctuation and ">>" removed. Numbers
stay as written, so "471" vs "four hundred seventy one" counts as errors.
WER = (substitutions + deletions + insertions) / words in the 608 text;
hits = 608 words matched.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "relay"))


def extract(ts, prefix):
    import av
    import numpy as np
    import wave
    import cc608dec

    c = av.open(ts)
    v = next(s for s in c.streams if s.type == "video")
    a = next(s for s in c.streams if s.type == "audio")
    res = av.AudioResampler(format="s16", layout="mono", rate=16000)
    frames, cc = [], []
    for pkt in c.demux(v, a):
        if pkt.stream is v:
            if pkt.pts is not None:
                cc.append((pkt.pts, cc608dec.cc_pairs(bytes(pkt))))
        else:
            for f in pkt.decode():
                for r in res.resample(f):
                    frames.append(r.to_ndarray().reshape(-1))
    with wave.open(prefix + ".wav", "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.concatenate(frames).astype("<i2").tobytes())
    dec, texts = cc608dec.Decoder(), []
    for _, pairs in sorted(cc, key=lambda x: x[0]):   # presentation order
        t = dec.feed(pairs)
        if t and (not texts or t != texts[-1]):
            texts.append(t)
    with open(prefix + ".608.txt", "w") as f:
        f.write("\n".join(texts) + "\n")
    print(f"{prefix}.wav: {sum(len(x) for x in frames) / 16000:.0f} s; {prefix}.608.txt: {len(texts)} captions, "
          f"{len(norm(' '.join(texts)))} words")


def norm(text):
    text = text.lower().replace(">>", " ").replace("’", "'")
    text = re.sub(r"[^\w\s']", " ", text)
    return [w.strip("'") for w in text.split() if w.strip("'")]


def align(ref, hyp):
    """(substitutions, deletions, insertions, hits) by edit distance."""
    n, m = len(ref), len(hyp)
    prev = list(range(m + 1))
    ops = [[(0, 0, j, 0) for j in range(m + 1)]]
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        row = [(0, i, 0, 0)] + [None] * m
        for j in range(1, m + 1):
            same = ref[i - 1] == hyp[j - 1]
            cands = [(prev[j - 1] + (0 if same else 1), "d"), (prev[j] + 1, "del"), (cur[j - 1] + 1, "ins")]
            cost, kind = min(cands)
            cur[j] = cost
            if kind == "d":
                s, d, ins, h = ops[i - 1][j - 1]
                row[j] = (s + (0 if same else 1), d, ins, h + (1 if same else 0))
            elif kind == "del":
                s, d, ins, h = ops[i - 1][j]
                row[j] = (s, d + 1, ins, h)
            else:
                s, d, ins, h = row[j - 1]
                row[j] = (s, d, ins + 1, h)
        ops.append(row)
        prev = cur
        ops[i - 1] = None   # memory
    return ops[n][m]


def score(ref_file, hyps):
    ref = norm(open(ref_file).read())
    print(f"608 reference: {len(ref)} words")
    print(f"{'hypothesis':40} {'words':>6} {'WER':>6} {'hits':>6} {'sub':>5} {'del':>5} {'ins':>5}")
    for h in hyps:
        text = " ".join(json.loads(line).get("text", "") for line in open(h) if line.strip())
        hyp = norm(text)
        s, d, i, hits = align(ref, hyp)
        print(f"{os.path.basename(h):40} {len(hyp):>6} {(s + d + i) / max(1, len(ref)):>6.1%} "
              f"{hits / max(1, len(ref)):>6.1%} {s:>5} {d:>5} {i:>5}")


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(sys.argv[2], sys.argv[3])
    else:
        score(sys.argv[2], sys.argv[3:])

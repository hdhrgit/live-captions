# NVIDIA speech server (experimental, English only)

English captions from [nvidia/nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b)
(cache-aware streaming RNNT with punctuation and capitals, NVIDIA Open Model
License) on one NVIDIA GPU. It speaks the Apple speech server's protocol
(`mac/apple-speech`), so the relay uses it the same way: set "Apple speech
URL" (`apple_url`) to `http://<gpu-box>:8098` and give English channels
"ASR: Apple" (`"asr": "apple"`).

`/health` lists only `en-US`, so the relay keeps channels in other languages
on its own speech server. A stream asking for another locale gets 400.

All streams share one model. At each chunk step, the server runs every
stream that has a full chunk of new audio in one batch. Each stream keeps
its own encoder caches and decoder state.

## Install

See INSTALL.md ("NVIDIA GPU speech"). In short, as root on a Linux box with
an NVIDIA GPU and a driver for CUDA 12.6 or later:

```sh
./gpu/nemotron-speech/install.sh
```

It installs torch (CUDA 12.6 wheels) and `nemo_toolkit[asr]==2.7.3` into
`/venv/main` if that exists, else `/opt/nemotron-speech/venv`. It downloads
the model to `/opt/nemotron-speech/models` and writes the settings to
`/opt/nemotron-speech/env`. It then runs the server as the supervisor service
`nemotron-speech`, logging to `/var/log/nemotron-speech.log`.

It doesn't install NVIDIA drivers. `run.sh` puts torch's bundled CUDA
libraries on `LD_LIBRARY_PATH`.

After changing `/opt/nemotron-speech/env`, run
`supervisorctl restart nemotron-speech`.

| Setting | Default | |
|---|---|---|
| `PORT` | 8098 | |
| `MAX_SESSIONS` | 128 | streams at once; more get 503 busy |
| `NEMOTRON_CHUNK_MS` | 560 | 80, 160, 560 or 1120: latency vs accuracy (att_context_size [70, ms/80-1]) |
| `NEMOTRON_ATT_CONTEXT` | | e.g. `70,13`; overrides the chunk setting |
| `NEMOTRON_AMP` | bf16 | `fp32` or `fp16`; bf16 falls back to fp32 on GPUs without it |
| `FINAL_PAUSE_S` | 1.2 | a pause this long ends a result (also ended at a sentence end once the next word starts) |
| `MAX_WORDS`, `MAX_SPAN_S` | 40, 12 | longer utterances are finalized in pieces |
| `MAX_BEHIND_S` | 10 | a stream further behind than this loses its oldest audio |
| `MAX_BATCH` | 256 | streams per GPU step; more ready streams go in further steps. A step that runs out of GPU memory is retried in halves |
| `BATCH_WAIT_MS` | 15 | wait for other streams before running a step |

Install options (environment of `install.sh`): `PREFIX`, `PORT`,
`MAX_SESSIONS`, `NEMOTRON_CHUNK_MS`, `TORCH_INDEX`, and `NEMO_SPEC`.

## Check it

```sh
curl http://localhost:8098/health
python bench/apple_bench.py --url http://localhost:8098 --wav speech.wav --levels 1,8,16,32,64
```

`/health` shows:

- `"engine": "nemotron"`, the GPU and the chunk size;
- the sessions and the step time (`step_ms_p50` / `p95`);
- the average batch size and the GPU memory;
- the audio dropped by streams that fell behind.

## Capacity (RTX 3060 12 GB)

Measured with `bench/apple_bench.py`, 60 s of English audiobook speech per
stream in real time, 560 ms chunks. Each cell is p50 / p95 seconds from the
end of speech to its final result:

| Streams | bf16 | fp32 |
|---|---|---|
| 1 | 0.93 / 1.16 | 0.90 / 1.14 |
| 64 | | 1.07 / 1.35 |
| 96 | 1.19 / 1.48 | 1.17 / 1.45 |
| 128 | 1.27 / 1.57 | 2.46 / 3.35 |
| 160 | 1.36 / 1.68 | 8.4 / 11.7, audio dropped |
| 192 | 1.84 / 2.96 | |

bf16 gave the same text as fp32 in the sample compared. No final results
were missing at any level that held.

Accuracy was measured against the stations' own CEA-608 captions, using 10
min of two over-the-air channels (`tools/wer608.py`, the same audio for
both). It heard as many of the captioned words as Apple speech: 89 % against
88 %, and 81 % against 79 %. Apple's captions still read cleaner: it writes
numbers as digits, and more of its results are whole sentences.

## Final results

A final result goes out:

- at a sentence end (`.`, `?` or `!`, once the next word has started; not
  after `Mr.` or `U.S.`);
- after `FINAL_PAUSE_S` of audio with no new words;
- when an utterance gets longer than `MAX_WORDS` or `MAX_SPAN_S`.

Results start with a capital letter. Word times come from the encoder frame
(80 ms) each token was decoded on.

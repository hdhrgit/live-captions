#!/bin/sh
# Install or upgrade the captions-dvr NVIDIA speech server
# (nvidia/nemotron-speech-streaming-en-0.6b on one GPU, the Apple speech
# protocol on port 8098; experimental, English only). For a Linux box with an
# NVIDIA GPU and a driver for CUDA 12.6 or later (e.g. a stock "NVIDIA CUDA"
# Ubuntu image on a rented GPU). Run as root from a checkout:
#   ./gpu/nemotron-speech/install.sh
#   PORT=8098 MAX_SESSIONS=128 NEMOTRON_CHUNK_MS=560 ./gpu/nemotron-speech/install.sh
# Does not install NVIDIA drivers. Python packages go into /venv/main if it
# exists (some GPU cloud images have it), else into $PREFIX/venv.
set -eu
SRC=$(cd "$(dirname "$0")" && pwd)
PREFIX=${PREFIX:-/opt/nemotron-speech}
PORT=${PORT:-8098}
MAX_SESSIONS=${MAX_SESSIONS:-128}
CHUNK_MS=${NEMOTRON_CHUNK_MS:-560}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}
NEMO_SPEC=${NEMO_SPEC:-nemo_toolkit[asr]==2.7.3}
REPO=nvidia/nemotron-speech-streaming-en-0.6b
FILE=nemotron-speech-streaming-en-0.6b.nemo

if ! nvidia-smi; then
    echo "FAIL: nvidia-smi doesn't work: no NVIDIA GPU or driver here (this script doesn't install drivers)"
    exit 1
fi
mkdir -p "$PREFIX/models"

if ! command -v uv >/dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    PATH="$HOME/.local/bin:$PATH"
fi
uv --version
if [ -x /venv/main/bin/python ]; then
    VENV=/venv/main
else
    VENV=$PREFIX/venv
    [ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
fi
PY=$VENV/bin/python
echo "Python: $PY ($("$PY" -V))"

echo "Installing torch from $TORCH_INDEX ..."
uv pip install --python "$PY" --index-url "$TORCH_INDEX" torch
echo "Installing $NEMO_SPEC ..."
uv pip install --python "$PY" Cython packaging
uv pip install --python "$PY" "$NEMO_SPEC" "huggingface_hub[cli]"

echo "Downloading $REPO/$FILE (2.5 GB, once) ..."
"$VENV/bin/hf" download "$REPO" "$FILE" --local-dir "$PREFIX/models"

cp "$SRC/server.py" "$SRC/engine.py" "$SRC/run.sh" "$PREFIX/"
chmod +x "$PREFIX/run.sh"
echo "$PY" > "$PREFIX/python"
if [ ! -f "$PREFIX/env" ]; then
    cat > "$PREFIX/env" <<ENV
PORT=$PORT
MAX_SESSIONS=$MAX_SESSIONS
NEMOTRON_MODEL=$PREFIX/models/$FILE
NEMOTRON_CHUNK_MS=$CHUNK_MS
ENV
fi
echo "Settings ($PREFIX/env):"
cat "$PREFIX/env"
. "$PREFIX/env"

echo "Checking that torch sees the GPU ..."
SP=$("$PY" -c "import site; print(site.getsitepackages()[0])")
LD_LIBRARY_PATH="$(ls -d "$SP"/nvidia/*/lib 2>/dev/null | tr "\n" ":")${LD_LIBRARY_PATH:-}" \
    "$PY" -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'GPU', torch.cuda.get_device_name(0))"

LOG=/var/log/nemotron-speech.log
if command -v supervisorctl >/dev/null && [ -d /etc/supervisor/conf.d ]; then
    cat > /etc/supervisor/conf.d/nemotron-speech.conf <<CONF
[program:nemotron-speech]
command=$PREFIX/run.sh
autostart=true
autorestart=true
stopasgroup=true
killasgroup=true
redirect_stderr=true
stdout_logfile=$LOG
stdout_logfile_maxbytes=50MB
stdout_logfile_backups=2
CONF
    supervisorctl reread
    supervisorctl update
    supervisorctl restart nemotron-speech
else
    echo "No supervisor: starting it with nohup (it won't come back after a reboot)"
    pkill -f "$PREFIX/server.py" || true
    nohup "$PREFIX/run.sh" >> "$LOG" 2>&1 &
fi

echo "Waiting for the model to load (log: $LOG) ..."
i=0
until curl -fsS "http://localhost:$PORT/health" 2>/dev/null | grep -q '"ok": true'; do
    i=$((i + 1))
    if [ $i -ge 300 ]; then
        echo "FAIL: not ready after 300 s; last log lines:"
        tail -n 40 "$LOG"
        exit 1
    fi
    sleep 1
done
curl -fsS "http://localhost:$PORT/health"
echo
echo "OK: NVIDIA speech server on port $PORT. Relay: apple_url http://<this-box>:$PORT, channel option asr apple."

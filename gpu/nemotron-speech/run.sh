#!/bin/sh
# Start the NVIDIA speech server in the foreground (install.sh makes it a
# supervisor service that runs this). Settings come from the environment or
# from $PREFIX/env (KEY=value lines), see server.py.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "$HERE/env" ] && { set -a; . "$HERE/env"; set +a; }
PY=${PYTHON:-$(cat "$HERE/python" 2>/dev/null || command -v python3)}
# torch brings its CUDA libraries as pip packages (site-packages/nvidia/*/lib);
# some loaders only find them on LD_LIBRARY_PATH.
SP=$("$PY" -c "import site; print(site.getsitepackages()[0])")
LIBS=$(ls -d "$SP"/nvidia/*/lib 2>/dev/null | tr "\n" ":")
export LD_LIBRARY_PATH="$LIBS${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
exec "$PY" "$HERE/server.py"

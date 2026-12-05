#!/bin/bash
# One-time setup: create the Python environment in /scratch and install dependencies.
# Run on a CPU compute node:  srun -p short --cpus-per-task=4 --mem=16G --time=02:00:00 --pty bash
#                             bash scripts/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."

SCRATCH_DIR=/scratch/$USER/genai
mkdir -p "$SCRATCH_DIR"
export PIP_CACHE_DIR=$SCRATCH_DIR/pip_cache

# A Python between 3.10 and 3.12 is required. The module name varies; list options with
# `module avail python` or `module avail anaconda` and set PY_MODULE accordingly.
PY_MODULE=${PY_MODULE:-anaconda3}
module load "$PY_MODULE" 2>/dev/null || echo "module $PY_MODULE not found, using system python3"
python3 --version
python3 -c 'import sys; v=sys.version_info; sys.exit(0 if (3,10) <= v[:2] <= (3,12) else 1)' || {
  echo "Python 3.10-3.12 required. Run: module avail python  (or anaconda), then"
  echo "  PY_MODULE=<module name> bash scripts/setup_env.sh"
  exit 1
}

python3 -m venv "$SCRATCH_DIR/venv"
source "$SCRATCH_DIR/venv/bin/activate"
pip install --upgrade pip
pip install -r requirements-gpu.txt
python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)"

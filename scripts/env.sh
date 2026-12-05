#!/bin/bash
# Shared environment for every job on the cluster. Sourced by the sbatch scripts.
# Large files (Python env, model weights, dataset cache) live in /scratch because
# the /home quota is small. Results stay inside the repo under /home.

export SCRATCH_DIR=/scratch/$USER/genai
export HF_HOME=$SCRATCH_DIR/hf_cache
export VENV_DIR=$SCRATCH_DIR/venv
export PIP_CACHE_DIR=$SCRATCH_DIR/pip_cache

# Model weights and datasets are downloaded once by scripts/download.sh;
# GPU jobs then run offline so they never depend on network access.
if [ "${GENAI_ONLINE:-0}" != "1" ]; then
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
fi

module load "${PY_MODULE:-anaconda3}" 2>/dev/null || true
source "$VENV_DIR/bin/activate"

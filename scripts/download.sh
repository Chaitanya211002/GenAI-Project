#!/bin/bash
# One-time download of model weights and datasets into $HF_HOME (/scratch).
# Run on a CPU compute node after setup_env.sh:  bash scripts/download.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export GENAI_ONLINE=1
source scripts/env.sh
mkdir -p "$HF_HOME"

python - <<'PY'
from huggingface_hub import snapshot_download
from datasets import load_dataset
from src.config import MODELS

for tag, name in MODELS.items():
    path = snapshot_download(name)
    print(f"{tag}: {path}")

for split in ["train", "test"]:
    load_dataset("openai/gsm8k", "main", split=split)
    load_dataset("fancyzhx/ag_news", split=split)
print("datasets cached")
PY

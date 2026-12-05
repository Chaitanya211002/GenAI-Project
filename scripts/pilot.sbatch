#!/bin/bash
#SBATCH --job-name=genai-pilot
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Pilot on the train split for all three models, one Python process per model
# so GPU memory is fully released between models.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
nvidia-smi

for MODEL in qwen-1.5b qwen-7b qwen-14b; do
  echo "=== pilot: $MODEL ==="
  python -m src.generate --model "$MODEL" --which pilot
done

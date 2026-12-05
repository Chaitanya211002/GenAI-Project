#!/bin/bash
#SBATCH --job-name=genai-main
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Main run for one model on the test split.
# Usage:  sbatch --export=ALL,MODEL=qwen-7b scripts/main.sbatch
# Resubmitting the same command resumes an interrupted run.
set -euo pipefail
: "${MODEL:?set MODEL, e.g. sbatch --export=ALL,MODEL=qwen-7b scripts/main.sbatch}"
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
nvidia-smi

python -m src.generate --model "$MODEL" --which eval

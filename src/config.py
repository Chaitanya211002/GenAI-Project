"""Single source of truth for every experiment setting.

Change values here, never in notebooks. Changing MAX_TOKENS, BACKEND, DTYPE,
prompts or schemas after main runs start invalidates existing results.
"""
import os

SEED = 42

# Models: one family, three sizes, all bf16 (requires an Ampere-or-newer GPU: A100, H100, H200).
MODELS = {
    "qwen-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen-14b": "Qwen/Qwen2.5-14B-Instruct",
}
DTYPE = "bfloat16"
MAX_MODEL_LEN = 4096          # prompt + output; keeps GPU memory predictable

TASKS = ["gsm8k", "agnews"]
CONDITIONS = ["C1", "C2", "C3", "C4", "C5"]
CONSTRAINED = {"C3", "C4", "C5"}

# Sample sizes
N_EVAL = 500                  # per task, from the TEST split
N_PILOT = 50                  # per task, from the TRAIN split (for choosing max_tokens)

# Decoding
TEMPERATURE = 0.0
PILOT_MAX_TOKENS = 2048       # generous cap used ONLY in the pilot, to measure lengths
MAX_TOKENS = 1152               # set from the train-split pilot, see src/pilot_tokens.py
BACKEND = "xgrammar"          # set explicitly; never "auto"
CHUNK_SIZE = 50               # prompts per llm.generate call; one chunk is the most a disconnect can lose

# Paths (overridable through environment variables)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
RESULTS_ROOT = os.environ.get("GENAI_RESULTS", os.path.join(REPO_ROOT, "results"))
PILOT_ROOT = os.environ.get("GENAI_PILOT", os.path.join(REPO_ROOT, "results_pilot"))
ANALYSIS_DIR = os.path.join(REPO_ROOT, "analysis")

AGNEWS_LABELS = ["World", "Sports", "Business", "Sci/Tech"]

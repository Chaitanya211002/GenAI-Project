# GenAI-Project

**Does grammar-constrained JSON output hurt LLM reasoning, and is schema field order the cause?**
CS6180 Foundations of Generative AI, Fall 2026, Northeastern University.

## Design

| Factor | Values |
|---|---|
| Tasks | GSM8K (multi-step reasoning), AG News (classification control), 500 test examples each, seed 42 |
| Models | Qwen2.5-Instruct 1.5B, 7B, 14B, bf16 |
| Decoding | greedy, one fixed `max_tokens` for every run, vLLM structured outputs (xgrammar backend), one NVIDIA H200 |

| Condition | Output | Enforced? |
|---|---|---|
| C1 | free text, final-answer line | no |
| C2 | JSON `{reasoning, answer}` requested in prompt | no |
| C3 | JSON `{answer, reasoning}` | yes |
| C4 | JSON `{reasoning, answer}` | yes |
| C5 | JSON `{answer}` | yes |

## Code structure

```
src/
  config.py            every setting (models, max_tokens, backend, seed, paths)
  data.py              loads GSM8K / AG News into one format
  sample_data.py       samples the fixed example IDs into data/
  prompts.py           prompt templates (conditions differ only in the format instruction)
  schemas.py           JSON schemas for C3-C5
  generate.py          vLLM generation, resumable JSONL + meta.json (GPU only)
  extract.py           the single answer-extraction / scoring path
  checks.py            key-order verification and reasoning-to-answer consistency
  pilot_tokens.py      chooses max_tokens from the train-split pilot
  score.py             raw JSONL -> analysis/scored.csv
  analyze.py           tables (accuracy + CIs, McNemar, truncation, key order, consistency,
                       reasoning length, difficulty) and figures
  make_fake_results.py synthetic data for testing the analysis locally
  download.py          one-time download of models and datasets
notebooks/
  explorer_setup.ipynb one-time GPU environment and downloads on Explorer
  explorer_run.ipynb   pilot and main runs on an Explorer GPU session
  analysis.ipynb       scoring, tables, figures and drill-down (local)
tests/                 CPU unit tests
logs/                  run logs (not committed)
data/                  fixed example IDs (committed)
results/               raw model outputs (JSONL)
analysis/              tables, figures, hand-labelled errors
```

## Reproduce

Local (no GPU):
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
python -m src.sample_data
```

GPU (Northeastern Explorer, JupyterLab through Open OnDemand, one H200):
1. `notebooks/explorer_setup.ipynb` once (environment in `/scratch`, model and dataset downloads).
2. `notebooks/explorer_run.ipynb`: pilot, set `MAX_TOKENS` in `src/config.py`, then the main runs.

Analysis (local, after copying results into `results/`): `notebooks/analysis.ipynb`, or
```
python -m src.score
python -m src.analyze
```

## Methodology checklist

Every item below is produced by `src/analyze.py` or recorded in `*.meta.json`:

1. `MAX_TOKENS` value and the rule used to choose it (train-split pilot, `analysis/pilot_token_lengths.csv`)
2. Truncation rate per condition, and accuracy with truncated outputs excluded
3. vLLM version, structured-output backend, torch/CUDA versions, GPU
4. Key-order verification for C3-C5 (raw output order vs schema order)
5. C3/C4 reasoning-to-answer consistency
6. Reasoning length (C1 vs C3 vs C4)
7. Accuracy by GSM8K difficulty (reasoning steps in the reference solution)
8. Error analysis on sampled failures (manual labels)

Statistics: bootstrap 95% CIs on accuracy, exact McNemar tests on paired comparisons.

## Requirements

`requirements.txt` (local analysis) and `requirements-gpu.txt` (generation). Exact versions used for the
reported results are recorded in each run's `*.meta.json`.

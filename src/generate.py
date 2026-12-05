"""Generation with vLLM. Requires an NVIDIA GPU with bf16 support.

Usage (on a GPU node, e.g. from notebooks/explorer_run.ipynb):
    python -m src.generate --model qwen-1.5b --which pilot   # train split, generous token cap
    python -m src.generate --model qwen-1.5b --which eval    # test split, needs config.MAX_TOKENS

Output: {root}/{task}/{model_tag}/{condition}.jsonl  + {condition}.meta.json
Resumable: re-running skips example_ids already written. Refuses to append if
settings changed (meta mismatch), so one file never mixes settings.
"""
import hashlib, json, os, platform, random, subprocess, time
import numpy as np

from . import config as C
from .prompts import build_messages, template_hash
from .schemas import get_schema
from .extract import extract
from .sample_data import load_ids
from .data import load_by_ids


# ---------- setup helpers ----------

def seed_all():
    random.seed(C.SEED)
    np.random.seed(C.SEED)
    try:
        import torch
        torch.manual_seed(C.SEED)
    except ImportError:
        pass


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=C.REPO_ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def model_revision(name: str) -> str:
    """Commit hash of the model snapshot. Reads the local cache first so it works offline."""
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(name, local_files_only=True)
        return os.path.basename(os.path.normpath(path))
    except Exception:  # noqa: BLE001
        pass
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(name).sha
    except Exception:  # noqa: BLE001
        return "unknown"


def make_llm(model_tag: str):
    """Load one model. Sets the structured-output backend EXPLICITLY.

    vLLM renamed this API across versions, so we try the newer name first.
    Returns (llm, api_name). The api_name is logged in meta.json.
    """
    import torch
    from vllm import LLM
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bf16 (e.g. V100, T4). Use an A100, H100 or H200.")
    kw = dict(model=C.MODELS[model_tag], dtype=C.DTYPE, seed=C.SEED, max_model_len=C.MAX_MODEL_LEN)
    try:
        llm = LLM(**kw, structured_outputs_config={"backend": C.BACKEND})
        api = "structured_outputs"
    except TypeError:
        llm = LLM(**kw, guided_decoding_backend=C.BACKEND)
        api = "guided_decoding"
    print(f"Loaded {model_tag} with API={api}, backend={C.BACKEND}")
    return llm, api


def make_sampling_params(schema, max_tokens: int, api: str):
    from vllm import SamplingParams
    base = dict(temperature=C.TEMPERATURE, max_tokens=max_tokens, seed=C.SEED)
    if schema is None:
        return SamplingParams(**base)
    if api == "structured_outputs":
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(**base, structured_outputs=StructuredOutputsParams(json=schema))
    from vllm.sampling_params import GuidedDecodingParams
    return SamplingParams(**base, guided_decoding=GuidedDecodingParams(json=schema, backend=C.BACKEND))


def build_meta(model_tag, task, condition, split, max_tokens, api) -> dict:
    import torch, vllm
    return {
        "model_tag": model_tag,
        "model": C.MODELS[model_tag],
        "model_revision": model_revision(C.MODELS[model_tag]),
        "task": task,
        "condition": condition,
        "split": split,
        "max_tokens": max_tokens,
        "temperature": C.TEMPERATURE,
        "seed": C.SEED,
        "dtype": C.DTYPE,
        "max_model_len": C.MAX_MODEL_LEN,
        "vllm_version": vllm.__version__,
        "structured_output_api": api,
        "backend": C.BACKEND,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "schema": get_schema(task, condition),
        "prompt_template_hash": template_hash(task, condition),
        "git_commit": git_commit(),
        "python": platform.python_version(),
    }


# Fields allowed to differ between a stored meta and a new session.
META_IGNORE = {"git_commit", "model_revision"}


def check_or_write_meta(meta_path: str, meta: dict):
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            old = json.load(f)
        diffs = {k: (old.get(k), meta.get(k)) for k in set(old) | set(meta)
                 if k not in META_IGNORE and old.get(k) != meta.get(k)}
        if diffs:
            raise RuntimeError(
                f"Settings changed since this file was started, refusing to append.\n"
                f"File: {meta_path}\nDifferences (old, new): {diffs}\n"
                f"Either restore the old settings or move the old results aside."
            )
    else:
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=1)


def done_ids(path: str) -> set:
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {json.loads(line)["example_id"] for line in f if line.strip()}


# ---------- main loops ----------

def run_condition(llm, api, model_tag, task, condition, examples, split, root, max_tokens):
    out_dir = os.path.join(root, task, model_tag)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{condition}.jsonl")
    check_or_write_meta(os.path.join(out_dir, f"{condition}.meta.json"),
                        build_meta(model_tag, task, condition, split, max_tokens, api))

    finished = done_ids(path)
    todo = [ex for ex in examples if ex["id"] not in finished]
    print(f"[{model_tag} | {task} | {condition}] {len(finished)} done, {len(todo)} to go")
    if not todo:
        return

    tok = llm.get_tokenizer()
    sp = make_sampling_params(get_schema(task, condition), max_tokens, api)

    with open(path, "a") as f:
        for start in range(0, len(todo), C.CHUNK_SIZE):
            chunk = todo[start:start + C.CHUNK_SIZE]
            prompts = [tok.apply_chat_template(build_messages(task, condition, ex["input"]),
                                               tokenize=False, add_generation_prompt=True)
                       for ex in chunk]
            outputs = llm.generate(prompts, sp, use_tqdm=False)
            for ex, prompt, out in zip(chunk, prompts, outputs):
                o = out.outputs[0]
                ext = extract(task, condition, o.text)
                parsed = ext["parsed"]
                if isinstance(parsed, dict) and isinstance(parsed.get("reasoning"), str):
                    reasoning_tokens = len(tok.encode(parsed["reasoning"], add_special_tokens=False))
                elif condition == "C1":
                    reasoning_tokens = len(o.token_ids)
                else:
                    reasoning_tokens = None
                row = {
                    "example_id": ex["id"],
                    "task": task,
                    "model": model_tag,
                    "condition": condition,
                    "split": split,
                    "input": ex["input"],
                    "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest()[:16],
                    "raw_output": o.text,
                    "finish_reason": o.finish_reason,
                    "num_output_tokens": len(o.token_ids),
                    "reasoning_tokens": reasoning_tokens,
                    "parsed": parsed,
                    "parse_error": ext["parse_error"],
                    "extracted_answer": ext["answer"],
                    "extraction_path": ext["path"],
                    "gold": ex["gold"],
                    "steps": ex["steps"],
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
            print(f"  wrote {min(start + C.CHUNK_SIZE, len(todo))}/{len(todo)}")


def run_model(model_tag, which="eval", tasks=None, conditions=None):
    """which='pilot' -> train split, PILOT_MAX_TOKENS, PILOT_ROOT.
       which='eval'  -> test split,  MAX_TOKENS (must be set), RESULTS_ROOT."""
    seed_all()
    if which == "eval":
        if C.MAX_TOKENS is None:
            raise RuntimeError("Set MAX_TOKENS in src/config.py after the pilot before main runs.")
        max_tokens, root = C.MAX_TOKENS, C.RESULTS_ROOT
    elif which == "pilot":
        max_tokens, root = C.PILOT_MAX_TOKENS, C.PILOT_ROOT
    else:
        raise ValueError("which must be 'pilot' or 'eval'")

    llm, api = make_llm(model_tag)          # load ONCE per session
    for task in (tasks or C.TASKS):
        split, ids = load_ids(task, which)
        examples = load_by_ids(task, split, ids)
        for condition in (conditions or C.CONDITIONS):
            run_condition(llm, api, model_tag, task, condition, examples, split, root, max_tokens)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Run one model over all tasks and conditions.")
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--which", required=True, choices=["pilot", "eval"])
    ap.add_argument("--tasks", nargs="*", default=None, choices=C.TASKS)
    ap.add_argument("--conditions", nargs="*", default=None, choices=C.CONDITIONS)
    args = ap.parse_args()
    run_model(args.model, which=args.which, tasks=args.tasks, conditions=args.conditions)


if __name__ == "__main__":
    main()

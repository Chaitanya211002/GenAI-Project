"""Sample the fixed example IDs ONCE and save them to data/.

Usage:  python -m src.sample_data
The ID files in data/ are committed. Every later run reads them and never re-samples.
"""
import json, os, random
from .config import SEED, TASKS, N_EVAL, N_PILOT, DATA_DIR
from .data import load_task


def sample_ids(task: str, split: str, n: int) -> list:
    examples = load_task(task, split)
    rng = random.Random(SEED)
    picked = rng.sample([ex["id"] for ex in examples], n)
    return sorted(picked, key=lambda s: int(s.rsplit("-", 1)[1]))


def load_ids(task: str, which: str) -> tuple:
    """which = 'eval' or 'pilot'. Returns (split, ids)."""
    with open(os.path.join(DATA_DIR, f"{task}_{which}_ids.json")) as f:
        d = json.load(f)
    return d["split"], d["ids"]


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    for task in TASKS:
        for split, n, name in [("test", N_EVAL, "eval"), ("train", N_PILOT, "pilot")]:
            path = os.path.join(DATA_DIR, f"{task}_{name}_ids.json")
            if os.path.exists(path):
                print(f"exists, not overwriting: {path}")
                continue
            ids = sample_ids(task, split, n)
            with open(path, "w") as f:
                json.dump({"task": task, "split": split, "seed": SEED, "ids": ids}, f, indent=1)
            print(f"wrote {len(ids)} ids -> {path}")


if __name__ == "__main__":
    main()

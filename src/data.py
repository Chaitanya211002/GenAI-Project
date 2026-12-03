"""Load GSM8K and AG News into one common format.

Every example becomes a dict:
  {"id": str, "task": str, "input": str, "gold": str, "steps": int | None}
"""
from .config import AGNEWS_LABELS


def gsm8k_gold(solution: str) -> str:
    """The gold answer is the number after '####' in the reference solution."""
    return solution.split("####")[-1].strip().replace(",", "")


def gsm8k_steps(solution: str) -> int:
    """Number of reasoning steps = non-empty lines before '####'."""
    body = solution.split("####")[0]
    return sum(1 for line in body.strip().splitlines() if line.strip())


def load_task(task: str, split: str) -> list:
    from datasets import load_dataset  # imported here so unit tests don't need it

    if task == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split=split)
        return [
            {
                "id": f"gsm8k-{split}-{i}",
                "task": "gsm8k",
                "input": row["question"],
                "gold": gsm8k_gold(row["answer"]),
                "steps": gsm8k_steps(row["answer"]),
            }
            for i, row in enumerate(ds)
        ]
    if task == "agnews":
        ds = load_dataset("fancyzhx/ag_news", split=split)
        return [
            {
                "id": f"agnews-{split}-{i}",
                "task": "agnews",
                "input": row["text"],
                "gold": AGNEWS_LABELS[row["label"]],
                "steps": None,
            }
            for i, row in enumerate(ds)
        ]
    raise ValueError(f"unknown task {task}")


def load_by_ids(task: str, split: str, ids: list) -> list:
    by_id = {ex["id"]: ex for ex in load_task(task, split)}
    return [by_id[i] for i in ids]

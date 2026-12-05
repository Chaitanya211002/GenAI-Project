"""Score raw JSONL -> analysis/scored.csv. Never re-runs generation.

    python -m src.score            # main results
    python -m src.score --pilot    # pilot results (sanity checks)

Re-extracts every answer from raw_output through src/extract.py so there is
exactly one scoring path.
"""
import argparse, os
import pandas as pd
from . import config as C
from .io_utils import load_results
from .extract import extract, is_correct
from .checks import key_order_ok, consistency, reasoning_implied_answer


def score_rows(rows: list) -> pd.DataFrame:
    out = []
    for r in rows:
        task, cond, raw = r["task"], r["condition"], r["raw_output"]
        ext = extract(task, cond, raw)
        implied = reasoning_implied_answer(task, ext["parsed"]) if cond in {"C3", "C4"} else None
        out.append({
            "example_id": r["example_id"],
            "task": task,
            "model": r["model"],
            "condition": cond,
            "gold": r["gold"],
            "answer": ext["answer"],
            "correct": is_correct(task, ext["answer"], r["gold"]),
            "truncated": r["finish_reason"] == "length",
            "parse_ok": ext["parse_error"] is None if cond != "C1" else ext["answer"] is not None,
            "extraction_path": ext["path"],
            "key_order_ok": key_order_ok(cond, raw),
            "consistency": consistency(task, ext["parsed"]) if cond in {"C3", "C4"} else None,
            "reasoning_answer": implied,
            "reasoning_correct": is_correct(task, implied, r["gold"]) if implied is not None else None,
            "num_output_tokens": r["num_output_tokens"],
            "reasoning_tokens": r.get("reasoning_tokens"),
            "steps": r.get("steps"),
            "input": r.get("input"),
            "raw_output": raw,
        })
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    root = C.PILOT_ROOT if args.pilot else C.RESULTS_ROOT
    rows = load_results(root)
    if not rows:
        raise SystemExit(f"No results in {root}")
    df = score_rows(rows)
    os.makedirs(C.ANALYSIS_DIR, exist_ok=True)
    name = "scored_pilot.csv" if args.pilot else "scored.csv"
    df.to_csv(os.path.join(C.ANALYSIS_DIR, name), index=False)
    print(f"Scored {len(df)} outputs -> analysis/{name}\n")
    by = ["task", "model", "condition"]
    print("Accuracy:")
    print(df.groupby(by)["correct"].mean().unstack().round(3), "\n")
    print("Rows per file (expect N_PILOT or N_EVAL):")
    print(df.groupby(by).size().unstack(), "\n")
    print("Truncation rate:")
    print(df.groupby(by)["truncated"].mean().unstack().round(3), "\n")
    print("Parse / extraction success rate:")
    print(df.groupby(by)["parse_ok"].mean().unstack().round(3), "\n")
    ko = df[df["condition"].isin(["C3", "C4", "C5"])]
    print("Key order in schema order (C3-C5, parsed outputs only; must be 1.0):")
    print(ko.dropna(subset=["key_order_ok"]).groupby(by)["key_order_ok"].mean().unstack().round(3))


if __name__ == "__main__":
    main()

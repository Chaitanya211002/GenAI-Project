"""Derive MAX_TOKENS from the train-split pilot.

    python -m src.pilot_tokens

Prints the token-length distribution for C1 and C4 per model x task and a
suggested cap using the rule: ceil(max p99 x 1.5) rounded up to a multiple of 128.
The chosen value is recorded in src/config.py together with the rule used.
"""
import math, os
import numpy as np
import pandas as pd
from . import config as C
from .io_utils import load_results

RULE = "max over (model, task, C1/C4) of p99 output tokens, x 1.5, rounded up to a multiple of 128"


def main():
    rows = load_results(C.PILOT_ROOT)
    if not rows:
        raise SystemExit(f"No pilot results found in {C.PILOT_ROOT}")
    df = pd.DataFrame(rows)
    stats = []
    for (model, task, cond), g in df.groupby(["model", "task", "condition"]):
        t = g["num_output_tokens"].to_numpy()
        stats.append({
            "model": model, "task": task, "condition": cond, "n": len(t),
            "p50": np.percentile(t, 50), "p95": np.percentile(t, 95),
            "p99": np.percentile(t, 99), "max": t.max(),
            "truncated_at_pilot_cap": int((g["finish_reason"] == "length").sum()),
        })
    st = pd.DataFrame(stats)
    os.makedirs(C.ANALYSIS_DIR, exist_ok=True)
    st.to_csv(os.path.join(C.ANALYSIS_DIR, "pilot_token_lengths.csv"), index=False)
    print(st.to_string(index=False))

    ref = st[st["condition"].isin(["C1", "C4"])]
    p99 = ref["p99"].max()
    suggested = int(math.ceil(p99 * 1.5 / 128) * 128)
    print(f"\nRule: {RULE}")
    print(f"Largest C1/C4 p99 = {p99:.0f} tokens -> suggested MAX_TOKENS = {suggested}")
    if ref["truncated_at_pilot_cap"].sum() > 0:
        print("WARNING: some pilot outputs hit the pilot cap; raise PILOT_MAX_TOKENS and rerun the pilot.")
    if suggested + 600 > C.MAX_MODEL_LEN:
        print("WARNING: suggested cap plus prompt may exceed MAX_MODEL_LEN; raise MAX_MODEL_LEN.")


if __name__ == "__main__":
    main()

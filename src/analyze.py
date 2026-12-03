"""All tables and figures for the report. Reads analysis/scored.csv.

    python -m src.analyze            # main results
    python -m src.analyze --pilot    # pilot results

Writes tables to analysis/tables/ and figures to analysis/figures/.
Each section below produces one item of the methodology checklist in the README.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from . import config as C

MODEL_ORDER = list(C.MODELS)
PAIRS = [("C1", "C4"), ("C3", "C4"), ("C4", "C5"), ("C2", "C4"), ("C1", "C2"), ("C1", "C3")]


def bootstrap_ci(x, n_boot=2000, seed=C.SEED):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def order(df):
    df = df.copy()
    df["model"] = pd.Categorical(df["model"], MODEL_ORDER, ordered=True)
    return df.sort_values(["task", "model", "condition"])


# 1-2. accuracy (headline + truncation excluded), truncation, parse failures
def accuracy_table(df):
    rows = []
    for (task, model, cond), g in df.groupby(["task", "model", "condition"], observed=True):
        lo, hi = bootstrap_ci(g["correct"])
        kept = g[~g["truncated"]]
        rows.append({
            "task": task, "model": model, "condition": cond, "n": len(g),
            "accuracy": g["correct"].mean(), "ci_low": lo, "ci_high": hi,
            "accuracy_excl_truncated": kept["correct"].mean() if len(kept) else np.nan,
            "truncation_rate": g["truncated"].mean(),
            "parse_failure_rate": 1 - g["parse_ok"].mean(),
            "parse_failure_rate_excl_truncated": 1 - kept["parse_ok"].mean() if len(kept) else np.nan,
        })
    return order(pd.DataFrame(rows))


# 4. key order
def key_order_table(df):
    d = df[df["condition"].isin(["C3", "C4", "C5"])].copy()
    d = d[d["key_order_ok"].notna()]
    t = d.groupby(["task", "model", "condition"], observed=True)["key_order_ok"].agg(["mean", "count"])
    return t.rename(columns={"mean": "pct_in_order", "count": "n_parsed"}).reset_index()


# 5. consistency
def consistency_tables(df):
    d = df[df["condition"].isin(["C3", "C4"])].copy()
    rates = (d.groupby(["task", "model", "condition"], observed=True)["consistency"]
             .value_counts(normalize=True).unstack(fill_value=0).reset_index())
    split = (d[d["consistency"].isin(["consistent", "inconsistent"])]
             .groupby(["task", "model", "condition", "consistency"], observed=True)["correct"]
             .mean().unstack().add_prefix("accuracy_when_").reset_index())

    def case(r):
        if r["reasoning_correct"] is None or pd.isna(r["reasoning_correct"]):
            return "no_reasoning_answer"
        a, rr = bool(r["correct"]), bool(r["reasoning_correct"])
        return {(True, True): "both_right", (False, True): "answer_wrong_reasoning_right",
                (True, False): "answer_right_reasoning_wrong", (False, False): "both_wrong"}[(a, rr)]

    d["case"] = d.apply(case, axis=1)
    four = (d.groupby(["task", "model", "condition"], observed=True)["case"]
            .value_counts(normalize=True).unstack(fill_value=0).reset_index())
    return rates, split, four


# McNemar on paired comparisons
def mcnemar_table(df):
    rows = []
    for (task, model), g in df.groupby(["task", "model"], observed=True):
        wide = g.pivot_table(index="example_id", columns="condition", values="correct", aggfunc="first")
        for a, b in PAIRS:
            if a not in wide or b not in wide:
                continue
            pair = wide[[a, b]].dropna().astype(bool)
            only_a = int((pair[a] & ~pair[b]).sum())
            only_b = int((~pair[a] & pair[b]).sum())
            n = only_a + only_b
            p = binomtest(min(only_a, only_b), n, 0.5).pvalue if n else 1.0
            rows.append({"task": task, "model": model, "A": a, "B": b, "n_paired": len(pair),
                         "acc_A": pair[a].mean(), "acc_B": pair[b].mean(),
                         "A_right_B_wrong": only_a, "A_wrong_B_right": only_b, "p_value": p})
    return pd.DataFrame(rows)


# 6. reasoning length
def reasoning_length_table(df):
    d = df[df["condition"].isin(["C1", "C3", "C4"]) & df["reasoning_tokens"].notna()]
    return (d.groupby(["task", "model", "condition"], observed=True)["reasoning_tokens"]
            .agg(["mean", "median", "count"]).reset_index())


# 7. difficulty axis
def step_bin(s):
    if pd.isna(s):
        return None
    s = int(s)
    return "2 or fewer" if s <= 2 else ("3-4" if s <= 4 else "5+")


def difficulty_table(df):
    d = df[df["task"] == "gsm8k"].copy()
    d["step_bin"] = d["steps"].map(step_bin)
    t = (d.groupby(["model", "step_bin", "condition"], observed=True)["correct"].mean()
         .unstack().reset_index())
    if {"C3", "C4"} <= set(t.columns):
        t["gap_C4_minus_C3"] = t["C4"] - t["C3"]
    counts = d.groupby(["model", "step_bin"], observed=True)["example_id"].nunique().rename("n").reset_index()
    return t.merge(counts, on=["model", "step_bin"])


# 8. error export (labelled manually, not automatically)
def export_errors(df, n=60):
    d = df[df["condition"].isin(["C1", "C3", "C4"]) & ~df["correct"]]
    parts = [g.sample(min(n, len(g)), random_state=C.SEED) for _, g in d.groupby(["task", "condition"])]
    out = pd.concat(parts) if parts else d
    out = out[["example_id", "task", "model", "condition", "gold", "answer", "reasoning_answer",
               "truncated", "extraction_path", "input", "raw_output"]].copy()
    out["error_label"] = ""   # skipped_steps / right_reasoning_wrong_answer / early_commitment / format_failure / other
    out["notes"] = ""
    return out


# ---------- figures ----------

def fig_accuracy(acc, outdir):
    for task, g in acc.groupby("task"):
        fig, ax = plt.subplots(figsize=(7, 4))
        conds = sorted(g["condition"].unique())
        models = [m for m in MODEL_ORDER if m in set(g["model"].astype(str))]
        w = 0.8 / max(len(models), 1)
        for i, m in enumerate(models):
            gm = g[g["model"].astype(str) == m].set_index("condition").reindex(conds)
            x = np.arange(len(conds)) + i * w
            err = [gm["accuracy"] - gm["ci_low"], gm["ci_high"] - gm["accuracy"]]
            ax.bar(x, gm["accuracy"], w, yerr=err, capsize=3, label=m)
        ax.set_xticks(np.arange(len(conds)) + w * (len(models) - 1) / 2, conds)
        ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1); ax.set_title(f"{task}: accuracy by condition (95% CI)")
        ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(outdir, f"accuracy_{task}.png"), dpi=200)
        plt.close(fig)


def fig_four_way(four, outdir):
    cols = [c for c in ["both_right", "answer_wrong_reasoning_right", "answer_right_reasoning_wrong",
                        "both_wrong", "no_reasoning_answer"] if c in four.columns]
    for task, g in four.groupby("task"):
        g = g.copy(); g["label"] = g["model"].astype(str) + "\n" + g["condition"]
        fig, ax = plt.subplots(figsize=(9, 4))
        bottom = np.zeros(len(g))
        for c in cols:
            ax.bar(g["label"], g[c], bottom=bottom, label=c); bottom += g[c].to_numpy()
        ax.set_ylabel("Fraction of outputs"); ax.set_title(f"{task}: answer vs reasoning (C3 vs C4)")
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1)); fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"consistency_{task}.png"), dpi=200); plt.close(fig)


def fig_difficulty(diff, outdir):
    if diff.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = ["2 or fewer", "3-4", "5+"]
    for m in MODEL_ORDER:
        g = diff[diff["model"].astype(str) == m].set_index("step_bin").reindex(bins)
        if "gap_C4_minus_C3" in g and g["gap_C4_minus_C3"].notna().any():
            ax.plot(bins, g["gap_C4_minus_C3"], marker="o", label=m)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("Reasoning steps in reference solution"); ax.set_ylabel("Accuracy gap (C4 - C3)")
    ax.set_title("GSM8K: field-order gap by difficulty"); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(outdir, "difficulty_gap.png"), dpi=200); plt.close(fig)


def fig_size_trend(acc, outdir):
    fig, ax = plt.subplots(figsize=(6, 4))
    for task, g in acc.groupby("task"):
        p = g.pivot_table(index="model", columns="condition", values="accuracy", observed=True).reindex(MODEL_ORDER)
        if {"C1", "C3"} <= set(p.columns):
            ax.plot(p.index.astype(str), p["C1"] - p["C3"], marker="o", label=f"{task}: C1 - C3")
        if {"C3", "C4"} <= set(p.columns):
            ax.plot(p.index.astype(str), p["C4"] - p["C3"], marker="s", ls="--", label=f"{task}: C4 - C3")
    ax.axhline(0, color="grey", lw=0.8); ax.set_ylabel("Accuracy gap"); ax.set_title("Gaps vs model size")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(outdir, "size_trend.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    name = "scored_pilot.csv" if args.pilot else "scored.csv"
    df = pd.read_csv(os.path.join(C.ANALYSIS_DIR, name))
    for col in ["correct", "truncated", "parse_ok"]:
        df[col] = df[col].astype(bool)
    df["key_order_ok"] = df["key_order_ok"].map({True: True, False: False, "True": True, "False": False})
    df["reasoning_correct"] = df["reasoning_correct"].map({True: True, False: False, "True": True, "False": False})
    df = order(df)

    sub = "pilot" if args.pilot else "main"
    tdir = os.path.join(C.ANALYSIS_DIR, "tables", sub); fdir = os.path.join(C.ANALYSIS_DIR, "figures", sub)
    os.makedirs(tdir, exist_ok=True); os.makedirs(fdir, exist_ok=True)

    acc = accuracy_table(df); acc.to_csv(os.path.join(tdir, "accuracy.csv"), index=False)
    key_order_table(df).to_csv(os.path.join(tdir, "key_order.csv"), index=False)
    rates, split, four = consistency_tables(df)
    rates.to_csv(os.path.join(tdir, "consistency_rates.csv"), index=False)
    split.to_csv(os.path.join(tdir, "accuracy_by_consistency.csv"), index=False)
    four.to_csv(os.path.join(tdir, "answer_vs_reasoning_4way.csv"), index=False)
    mcnemar_table(df).to_csv(os.path.join(tdir, "mcnemar.csv"), index=False)
    reasoning_length_table(df).to_csv(os.path.join(tdir, "reasoning_length.csv"), index=False)
    diff = difficulty_table(df); diff.to_csv(os.path.join(tdir, "difficulty.csv"), index=False)
    err_path = os.path.join(C.ANALYSIS_DIR, f"errors_to_label_{sub}.csv")
    if os.path.exists(err_path):
        print(f"Not overwriting {err_path}: it may already contain manual labels.")
    else:
        export_errors(df).to_csv(err_path, index=False)

    fig_accuracy(acc, fdir); fig_four_way(four, fdir); fig_difficulty(diff, fdir); fig_size_trend(acc, fdir)
    print(f"Tables -> {tdir}\nFigures -> {fdir}")
    print(acc[["task", "model", "condition", "accuracy", "truncation_rate", "parse_failure_rate"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

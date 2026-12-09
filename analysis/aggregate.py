"""Aggregate runs across seeds: mean +- 95% bootstrap CI of final zero-shot scores, plus learning curves.

    python analysis/aggregate.py runs/tdjepa_dmc_walker_s* --out results/dmc_walker
"""
import argparse
import json
import os

import numpy as np


def load(run_dir):
    recs = [json.loads(line) for line in open(os.path.join(run_dir, "log.jsonl"))]
    return recs


def bootstrap_ci(x, n=10_000, alpha=0.05, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="results/agg")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    finals, curves = {}, {}
    for r in a.runs:
        recs = load(r)
        fin = [x for x in recs if x["kind"] == "eval_final"]
        if not fin:
            print(f"[skip] {r}: no final eval (failed/unfinished run)")
            continue
        for task, v in fin[-1]["per_task"].items():
            finals.setdefault(task, []).append(v)
        finals.setdefault("avg", []).append(fin[-1]["avg"])
        curves[r] = [(x["step"], x["avg"]) for x in recs if x["kind"] in ("eval", "eval_final")]
    summary = {}
    for task, vals in finals.items():
        m, lo, hi = bootstrap_ci(vals)
        summary[task] = dict(mean=m, ci95=[lo, hi], n_seeds=len(vals), per_seed=vals,
                             stderr=float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else None)
        print(f"{task:>10}: {m:8.2f}  95% CI [{lo:.2f}, {hi:.2f}]  (n={len(vals)})")
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for r, c in curves.items():
            s, v = zip(*c)
            ax.plot(s, v, alpha=0.8, label=os.path.basename(r.rstrip("/")))
        ax.set_xlabel("gradient steps")
        ax.set_ylabel("zero-shot score (avg over tasks)")
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "learning_curves.png"), dpi=150)
    except ImportError:
        print("matplotlib not available; skipping plot")


if __name__ == "__main__":
    main()

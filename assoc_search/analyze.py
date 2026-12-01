"""Summarise learning runs (episodes.jsonl from run.py): tables and a learning-curve plot.

  python -m assoc_search.analyze assoc_search/out/fork30                 # one run
  python -m assoc_search.analyze assoc_search/out/spoon_rep*  --block 5  # repeats, pooled by episode number

Time to find (TTF) is the sim time of the first detection. A search that did not find the
target counts as its whole sim time (a lower bound on its TTF), and is reported as a failure.
Several run directories are pooled: episode k of every run is grouped with episode k of the
others (each run is a repeat on its own scenes, starting from the same memory).

Tables
  overall   per variant: success rate, mean and median TTF, lifts, actions
  by block  mean TTF per block of episode numbers (1-10, 11-20, ...)
  paired    per block, each learner minus the baseline on the same scenes ("scratch" if it ran,
            else "greedy"): mean difference, its standard error, and how often the learner was
            faster (ties: within 0.5 s)
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

ORDER = ("greedy_orig", "greedy", "scratch", "learn", "strong", "oracle")
COLORS = {"greedy_orig": "#999999", "greedy": "#4c72b0", "scratch": "#c44e52", "learn": "#dd8452",
          "strong": "#8172b2", "oracle": "#55a868"}


def ttf(r):
    return r["found_at_s"] if r["found"] else r["sim_time_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--plot", default=None, help="plot path (default: curve.png in the first run dir)")
    args = ap.parse_args()

    by = defaultdict(dict)                                 # variant -> (rep, episode) -> row
    for rep, d in enumerate(args.run_dirs):
        with open(os.path.join(d, "episodes.jsonl")) as f:
            for r in map(json.loads, f):
                by[r["variant"]][(rep, r["episode"])] = r
    variants = [v for v in ORDER if v in by]
    keys = sorted(set.intersection(*(set(by[v]) for v in variants)))
    eps = sorted({e for _, e in keys})
    print(f"{len(args.run_dirs)} run(s), {len(keys)} scenes with every variant ({', '.join(variants)})\n")

    print(f"{'variant':12s} {'found':>7s} {'mean TTF':>9s} {'median':>7s} {'lifts':>6s} {'actions':>8s}")
    for v in variants:
        rs = [by[v][k] for k in keys]
        t = np.array([ttf(r) for r in rs])
        print(f"{v:12s} {np.mean([r['found'] for r in rs]):7.0%} {t.mean():8.1f}s {np.median(t):6.1f}s "
              f"{np.mean([r['lifts'] for r in rs]):6.1f} {np.mean([r['actions'] for r in rs]):8.1f}")

    base = "scratch" if "scratch" in variants else "greedy" if "greedy" in variants else None
    learners = [v for v in ("learn", "strong", "scratch") if v in variants and v != base]
    blocks = [eps[i:i + args.block] for i in range(0, len(eps), args.block)]
    print(f"\nmean TTF (s) per block of {args.block} episode numbers"
          + (f"; paired difference vs {base}: mean +- s.e. (faster / n)" if base and learners else ""))
    print(f"{'episodes':10s}" + "".join(f"{v:>9s}" for v in variants) + "".join(f"{v + '-' + base:>26s}" for v in learners))
    for b in blocks:
        ks = [k for k in keys if k[1] in b]
        line = f"{b[0] + 1:3d}-{b[-1] + 1:<6d}" + "".join(f"{np.mean([ttf(by[v][k]) for k in ks]):9.1f}" for v in variants)
        for v in learners:
            d = np.array([ttf(by[v][k]) - ttf(by[base][k]) for k in ks])
            se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
            line += f"{d.mean():+12.1f} +-{se:4.1f} ({int((d < -0.5).sum())}/{len(d)})"
        print(line)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for v in variants:
        per_ep = np.array([np.mean([ttf(by[v][k]) for k in keys if k[1] == e]) for e in eps])
        ax.plot(np.array(eps) + 1, np.cumsum(per_ep) / np.arange(1, len(eps) + 1), label=v, color=COLORS[v], lw=2)
    ax.set_xlabel("episode")
    ax.set_ylabel("running mean time to find (s, sim)")
    ax.set_title(", ".join(os.path.basename(os.path.normpath(d)) for d in args.run_dirs[:3])
                 + (" ..." if len(args.run_dirs) > 3 else ""))
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = args.plot or os.path.join(args.run_dirs[0], "curve.png")
    fig.savefig(out, dpi=120)
    print(f"\nplot: {out}")


if __name__ == "__main__":
    main()

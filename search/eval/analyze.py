#!/usr/bin/env python3
"""Summarise evaluation results (JSONL from run_eval.py): tables, paired comparisons, plots.

  python -m search.eval.analyze results/density.jsonl
  python -m search.eval.analyze results/*.jsonl --by-target --md results/summary.md --plots results/plots

Metrics per (level, variant)
  n / err        trials / trials that crashed or timed out (errors are excluded from the rest)
  success        detected within the sim-time budget, with a 95% Wilson interval
  med TTF        median time to find; failures count as +inf, so it is ">budget" if fewer than
                 half succeed (this is the median of the success-vs-time curve)
  mean TTF|ok    mean time to find over successful trials only
  norm TTF       median of found_at / oracle_time_est over successes (1.0 = omniscient searcher;
                 oracle is an optimistic straight-line estimate, so values are >= ~1)
  unc AUC        mean over [0, H] of the resolved uncertainty u(t) = 1 - POSSIBLE(t)/POSSIBLE(0),
                 with u = 1 after detection (unless the trial kept searching: *_explore variants).
                 Rewards ruling out the map quickly. H = --horizon (default 60 s).
  t90            median time until 90% of the start cells are ruled out (no detection credit;
                 meaningful mainly for *_explore variants, which do not stop at detection)
  lifts / wasted covers lifted per trial / lifts of a wrong cover before detection
  1st lift ok    covered targets with a lift: the first cover lifted was the right one
  plan s         wall-clock planning per trial (views + tasks)
  pred acc       sum(cells actually ruled out) / sum(cells predicted) over view plans
  pad-cov        trials where gripper pads touched a cover's walls/top while grasping (grasp quality)
  coll / disturb trials with any other collision / with the target moved > 5 mm

Paired comparison (--paired, default on when there are 2+ variants): trials matched on
(scene, planner seed); time-to-find with failures set to the budget; reports the median
paired difference with a bootstrap 95% interval, wins/losses, and a two-sided sign test.

Plots need matplotlib (pip install matplotlib); tables do not.
"""
import argparse
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np

ERROR = "error"
DEFAULT_HORIZON = 60.0                  # s, uncertainty AUC and plots


# ------------------------------------------------------------------ loading

def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    last = {}                                          # keep the last record of each trial_id
    for r in rows:
        last.pop(r["trial_id"], None)
        last[r["trial_id"]] = r
    return list(last.values())


def budget_of(r):
    b = r["config"].get("time_budget", float("inf"))
    return float(b) if b is not None else float("inf")


def ttf(r):
    """Time to find, +inf on failure."""
    return r["found_at"] if r.get("found") else float("inf")


# ------------------------------------------------------------------ statistics

def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def sign_test(wins, losses):
    """Two-sided exact binomial sign test p-value (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def bootstrap_median(x, n_boot=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, (n_boot, len(x))), 1)
    return float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def t_frac(r, frac=0.9):
    """First sim time at which `frac` of the start cells are ruled out (inf if never)."""
    n0 = max(r.get("cells_start", 1), 1)
    for t, p in zip(r.get("series_t", []), r.get("series_possible", [])):
        if 1 - p / n0 >= frac:
            return t
    return float("inf")


def uncertainty_curve(r, t_grid):
    """u(t) = 1 - POSSIBLE(t)/POSSIBLE(0), 1 after detection, held after the trial ends."""
    ts, ps = np.asarray(r.get("series_t", []), float), np.asarray(r.get("series_possible", []), float)
    n0 = max(r.get("cells_start", 1), 1)
    if len(ts) == 0:
        return np.zeros_like(t_grid)
    idx = np.searchsorted(ts, t_grid, side="right") - 1
    u = np.where(idx >= 0, 1 - ps[np.clip(idx, 0, None)] / n0, 0.0)
    if r.get("found") and r["config"].get("stop_on_detect", True):
        u[t_grid >= r["found_at"]] = 1.0
    return u


# ------------------------------------------------------------------ tables

def fmt_t(x, budget):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if math.isinf(x):
        return f">{budget:.0f}" if math.isfinite(budget) else "inf"
    return f"{x:.1f}"


def group_metrics(rs, horizon):
    ok = [r for r in rs if r.get("end_reason") != ERROR]
    n, k = len(ok), sum(bool(r.get("found")) for r in ok)
    m = {"n": len(rs), "err": len(rs) - n}
    if n == 0:
        return m
    budget = min(budget_of(r) for r in ok)
    lo, hi = wilson(k, n)
    times = np.array([ttf(r) for r in ok])
    found = times[np.isfinite(times)]
    norm = [r["found_at"] / r["oracle_time_est"] for r in ok
            if r.get("found") and r.get("oracle_time_est")]
    H = horizon or DEFAULT_HORIZON
    t_grid = np.linspace(0, H, 200)
    auc = float(np.mean([uncertainty_curve(r, t_grid).mean() for r in ok]))
    cov = [r for r in ok if r.get("target_type") == "covered" and r.get("first_lift_correct") is not None]
    pred = sum(sum(r.get("view_predicted", [])) for r in ok)
    gain = sum(sum(r.get("view_gained", [])) for r in ok)
    m.update({
        "success": k / n, "success_ci": (lo, hi), "budget": budget,
        "med_ttf": float(np.median(times)), "mean_ttf_ok": float(found.mean()) if len(found) else float("nan"),
        "norm_ttf": float(np.median(norm)) if norm else float("nan"),
        "auc": auc, "horizon": H, "t90": float(np.median([t_frac(r) for r in ok])),
        "lifts": float(np.mean([r.get("n_lifts", 0) for r in ok])),
        "wasted": float(np.mean([r.get("wasted_lifts", 0) for r in ok])),
        "first_lift_ok": (sum(r["first_lift_correct"] for r in cov) / len(cov)) if cov else float("nan"),
        "plan_s": float(np.mean([r.get("view_plan_wall", 0) + r.get("task_plan_wall", 0) for r in ok])),
        "pred_acc": gain / pred if pred else float("nan"),
        "coll": float(np.mean([bool(r.get("collisions")) for r in ok])),
        "padcov": float(np.mean([bool(r.get("pad_cover_contacts")) for r in ok])),
        "disturb": float(np.mean([r.get("target_disp", 0) > 0.005 for r in ok])),
        "reasons": Counter(r.get("end_reason") for r in rs),
    })
    return m


HEADER = ["level", "variant", "n", "err", "success [95% CI]", "med TTF", "mean TTF|ok", "norm TTF",
          "unc AUC", "t90", "lifts", "wasted", "1st lift ok", "plan s", "pred acc", "pad-cov", "coll", "disturb"]


def metrics_row(level, variant, m):
    if "success" not in m:
        return [level, variant, str(m["n"]), str(m["err"])] + ["-"] * (len(HEADER) - 4)
    pct = lambda x: "-" if math.isnan(x) else f"{100 * x:.0f}%"
    return [level, variant, str(m["n"]), str(m["err"]),
            f"{100 * m['success']:.0f}% [{100 * m['success_ci'][0]:.0f}-{100 * m['success_ci'][1]:.0f}]",
            fmt_t(m["med_ttf"], m["budget"]), fmt_t(m["mean_ttf_ok"], m["budget"]),
            "-" if math.isnan(m["norm_ttf"]) else f"{m['norm_ttf']:.2f}",
            f"{m['auc']:.3f}", fmt_t(m["t90"], m["budget"]), f"{m['lifts']:.2f}", f"{m['wasted']:.2f}", pct(m["first_lift_ok"]),
            f"{m['plan_s']:.1f}", "-" if math.isnan(m["pred_acc"]) else f"{m['pred_acc']:.2f}",
            pct(m["padcov"]), pct(m["coll"]), pct(m["disturb"])]


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def paired_table(rows, variants):
    by = defaultdict(dict)                             # (level, scene, pseed) -> variant -> record
    for r in rows:
        if r.get("end_reason") == ERROR:
            continue
        by[(r["level"], r["scene_id"], r["config"].get("planner_seed"))][r["variant"]] = r
    out = []
    levels = sorted({k[0] for k in by})
    for i, a in enumerate(variants):
        for b in variants[i + 1:]:
            for level in levels:
                d, w, l = [], 0, 0
                for key, vs in by.items():
                    if key[0] != level or a not in vs or b not in vs:
                        continue
                    ta, tb = (min(ttf(vs[v]), budget_of(vs[v])) for v in (a, b))
                    d.append(ta - tb)
                    w += ta < tb
                    l += ta > tb
                if not d:
                    continue
                med, lo, hi = bootstrap_median(d)
                out.append([level, f"{a} - {b}", str(len(d)), f"{med:+.1f} [{lo:+.1f}, {hi:+.1f}]",
                            f"{w}/{l}", f"{sign_test(w, l):.3g}"])
    return md_table(["level", "pair (TTF diff, s)", "pairs", "median diff [95% CI]", f"wins/losses (first)",
                     "sign-test p"], out)


# ------------------------------------------------------------------ plots

def plots(rows, out_dir, horizon):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping plots (pip install matplotlib)")
        return
    os.makedirs(out_dir, exist_ok=True)
    ok = [r for r in rows if r.get("end_reason") != ERROR]
    levels = list(dict.fromkeys(r["level"] for r in ok))
    variants = list(dict.fromkeys(r["variant"] for r in ok))
    budget = min((budget_of(r) for r in ok), default=180.0)
    H = horizon or DEFAULT_HORIZON
    t = np.linspace(0, H, 300)
    for name, fn, ylabel in (("success_vs_time", lambda rs: np.mean([[ttf(r) <= x for x in t] for r in rs], 0),
                              "fraction of trials found"),
                             ("uncertainty_vs_time", lambda rs: np.mean([uncertainty_curve(r, t) for r in rs], 0),
                              "mean resolved uncertainty u(t)")):
        fig, axes = plt.subplots(1, len(levels), figsize=(4 * len(levels), 3.4), sharey=True, squeeze=False)
        for ax, level in zip(axes[0], levels):
            for v in variants:
                rs = [r for r in ok if r["level"] == level and r["variant"] == v]
                if rs:
                    ax.plot(t, fn(rs), label=f"{v} (n={len(rs)})")
            ax.set_title(level)
            ax.set_xlabel("sim time (s)")
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel(ylabel)
        axes[0][-1].legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        path = os.path.join(out_dir, f"{name}.png")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"wrote {path}")


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--by-target", action="store_true", help="also split by target type (open / covered)")
    ap.add_argument("--horizon", type=float, help="s for the uncertainty AUC and plots (default: budget)")
    ap.add_argument("--no-paired", action="store_true")
    ap.add_argument("--md", help="also write the report as Markdown")
    ap.add_argument("--plots", metavar="DIR", help="write success/uncertainty-vs-time plots")
    args = ap.parse_args()

    rows = load(args.files)
    levels = list(dict.fromkeys(r["level"] for r in rows))
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    report = [f"# Evaluation: {len(rows)} trials, levels {levels}, variants {variants}", ""]

    groups = defaultdict(list)
    for r in rows:
        groups[(r["level"], r["variant"])].append(r)
    table, reasons = [], []
    for level in levels:
        for v in variants:
            if (level, v) in groups:
                m = group_metrics(groups[(level, v)], args.horizon)
                table.append(metrics_row(level, v, m))
                if "reasons" in m:
                    reasons.append([level, v, ", ".join(f"{k} {c}" for k, c in m["reasons"].most_common())])
    report += ["## Summary", "", md_table(HEADER, table), ""]

    if args.by_target:
        sub = []
        for level in levels:
            for tt in ("open", "covered"):
                for v in variants:
                    rs = [r for r in groups.get((level, v), []) if r.get("target_type") == tt]
                    if rs:
                        sub.append(metrics_row(f"{level} [{tt}]", v, group_metrics(rs, args.horizon)))
        report += ["## By target type", "", md_table(HEADER, sub), ""]

    if len(variants) > 1 and not args.no_paired:
        report += ["## Paired comparison (time to find, failures = budget; negative = first variant faster)", "",
                   paired_table(rows, variants), ""]

    report += ["## End reasons", "", md_table(["level", "variant", "counts"], reasons), ""]
    errs = [r for r in rows if r.get("end_reason") == ERROR]
    if errs:
        report += ["## Errors", ""] + [f"- `{r['trial_id']}`: {r.get('error')}" for r in errs[:20]] + [""]

    text = "\n".join(report)
    print(text)
    if args.md:
        os.makedirs(os.path.dirname(args.md) or ".", exist_ok=True)
        with open(args.md, "w") as f:
            f.write(text)
        print(f"wrote {args.md}")
    if args.plots:
        plots(rows, args.plots, args.horizon)


if __name__ == "__main__":
    main()

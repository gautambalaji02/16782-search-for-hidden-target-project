#!/usr/bin/env python3
"""Run planner variants on a scene suite, in parallel, headless. One JSON line per trial.

Trials = scenes x variants x planner seeds. Every variant sees the same scenes and the
same planner seeds, so results can be compared pairwise (analyze.py does).

  python -m search.eval.run_eval --suite smoke --seeds 3 --variants ig,random --workers 4
  python -m search.eval.run_eval --manifest results/density_suite.json --variants ig,random,ig_nolift \\
      --planner-seeds 3 --budget 180 --workers 12 --out results/density.jsonl

Output (--out, default results/<suite>.jsonl): each line is TrialResult.to_dict()
(search/trial.py) plus trial_id, scene_id, level, variant, git commit. The file is
appended to and the run is resumable: trials whose trial_id is already in the file
are skipped, so an interrupted run continues where it stopped (delete the file to
start over). A trial that raises, or exceeds --wall-timeout, is recorded with
end_reason "error" and the message, never silently dropped.

Rendering is offscreen (MUJOCO_GL=egl unless already set); workers are spawned
processes, each running one trial at a time with its own renderers.

Variants: add an entry to VARIANTS (TrialConfig fields to override).
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

VARIANTS = {
    "ig": dict(planner="ig"),
    "random": dict(planner="random"),
    "ig_nolift": dict(planner="ig", lift=False),        # how much does manipulation add
    "random_nolift": dict(planner="random", lift=False),
    # keep searching after detection: coverage-efficiency curves independent of the target position
    "ig_explore": dict(planner="ig", stop_on_detect=False),
    "random_explore": dict(planner="random", stop_on_detect=False),
}


class _WallTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise _WallTimeout()


def run_one(task):
    """Worker: run one trial, return a JSON-able dict (never raises)."""
    from search.scene_gen import SceneParams
    from search.trial import ERROR, Trial, TrialConfig

    meta = {k: task[k] for k in ("trial_id", "scene_id", "level", "variant", "git")}
    cfg = TrialConfig(seed=task["seed"], scene=SceneParams.from_dict(task["scene"]),
                      planner_seed=task["planner_seed"], max_plans=task["max_plans"],
                      time_budget=task["budget"], oracle=task["oracle"], **VARIANTS[task["variant"]])
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(task["wall_timeout"]))
    t0 = time.perf_counter()
    trial = None
    try:
        trial = Trial(cfg)
        out = trial.run().to_dict()
    except _WallTimeout:
        out = {"config": cfg.to_dict(), "end_reason": ERROR, "error": f"wall timeout {task['wall_timeout']} s"}
    except Exception as e:                                  # noqa: BLE001 - record and carry on
        out = {"config": cfg.to_dict(), "end_reason": ERROR,
               "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=8)}
    finally:
        signal.alarm(0)
        if trial is not None:
            try:
                trial.close()
            except Exception:                               # noqa: BLE001
                pass
    out.setdefault("found", False)
    out["wall_time"] = out.get("wall_time") or (time.perf_counter() - t0)
    return {**meta, **out}


def _git_commit():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], stderr=subprocess.DEVNULL) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:                                       # noqa: BLE001
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", help="suite manifest from search.eval.suite")
    src.add_argument("--suite", help="build the suite on the fly (no feasibility check)")
    ap.add_argument("--seeds", type=int, default=10, help="scenes per level (with --suite)")
    ap.add_argument("--levels", help="comma-separated subset of levels")
    ap.add_argument("--variants", default="ig,random", help=f"comma-separated, from {sorted(VARIANTS)}")
    ap.add_argument("--planner-seeds", type=int, default=1, help="planner RNG seeds per scene")
    ap.add_argument("--budget", type=float, default=180.0, help="sim-time budget per trial (s)")
    ap.add_argument("--max-plans", type=int, default=60)
    ap.add_argument("--no-oracle", action="store_true", help="skip the oracle-time estimate")
    ap.add_argument("--wall-timeout", type=float, default=1800.0, help="s of wall time per trial")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--limit", type=int, help="run at most this many (new) trials")
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.manifest:
        with open(args.manifest) as f:
            manifest = json.load(f)
        scenes, suite = manifest["scenes"], manifest["suite"]
    else:
        from search.eval.suite import scenes as make_scenes
        scenes, suite = make_scenes(args.suite, args.seeds), args.suite
    if args.levels:
        keep = set(args.levels.split(","))
        scenes = [s for s in scenes if s["level"] in keep]
    variants = args.variants.split(",")
    for v in variants:
        if v not in VARIANTS:
            sys.exit(f"unknown variant {v!r}; choose from {sorted(VARIANTS)}")

    out = args.out or f"results/{suite}.jsonl"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["trial_id"])

    git = _git_commit()
    tasks = []
    for s in scenes:
        for v in variants:
            for p in range(args.planner_seeds):
                tid = f"{s['scene_id']}/{v}/p{p}"
                if tid in done:
                    continue
                tasks.append({"trial_id": tid, "scene_id": s["scene_id"], "level": s["level"], "seed": s["seed"],
                              "scene": s["scene"], "variant": v, "planner_seed": p, "budget": args.budget,
                              "max_plans": args.max_plans, "oracle": not args.no_oracle,
                              "wall_timeout": args.wall_timeout, "git": git})
    if args.limit is not None:
        tasks = tasks[:args.limit]
    print(f"{suite}: {len(scenes)} scenes x {len(variants)} variants x {args.planner_seeds} planner seeds; "
          f"{len(done)} already in {out}, running {len(tasks)} with {args.workers} workers (code {git})")
    if not tasks:
        return

    os.environ.setdefault("MUJOCO_GL", "egl")
    t0, n_ok, n_found, n_err = time.time(), 0, 0, 0
    with open(out, "a") as f, ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(run_one, t) for t in tasks]
        try:
            for k, fut in enumerate(as_completed(futures), 1):
                r = fut.result()
                f.write(json.dumps(r) + "\n")
                f.flush()
                n_ok += 1
                n_found += bool(r.get("found"))
                n_err += r.get("end_reason") == "error"
                el = time.time() - t0
                eta = el / k * (len(tasks) - k)
                status = (f"found {r['found_at']:.1f}s" if r.get("found") else r.get("end_reason", "?"))
                if r.get("error"):
                    status += f" ({r['error'][:60]})"
                print(f"[{k}/{len(tasks)}  {el / 60:.1f} min, eta {eta / 60:.1f} min]  {r['trial_id']:32s} {status}",
                      flush=True)
        except KeyboardInterrupt:
            print("\ninterrupted: finished trials are saved; rerun the same command to resume")
            for fut in futures:
                fut.cancel()
            raise
    print(f"\ndone: {n_ok} trials, {n_found} found, {n_err} errors -> {out}")
    print(f"analyze: python -m search.eval.analyze {out}")


if __name__ == "__main__":
    main()

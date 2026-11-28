#!/usr/bin/env python3
"""Scene suites for evaluation: named sets of difficulty levels x scene seeds.

A level is a SceneParams; a scene is (level, seed). Same seeds are used at every
level (layouts still differ between levels, since the parameters change the draw).
Every planner variant runs on exactly the same scenes, so comparisons are paired.

  python -m search.eval.suite --list
  python -m search.eval.suite density --seeds 30 --out results/density_suite.json --check

--check compiles every scene (make_scene) and stores its features (target type,
cover count...) in the manifest, dropping scenes that cannot be generated. Without
it the runner generates scenes itself and records infeasible ones as errors.

Add a suite: add an entry to SUITES (level name -> SceneParams keyword arguments).
"""
import argparse
import json
import os
import time

from search.scene_gen import SceneParams

SUITES = {
    # quick end-to-end check of the pipeline
    "smoke": {
        "std": dict(),
        "wide": dict(workspace="wide"),
    },
    # clutter: more tall obstacles in the standard workspace
    "density": {
        "obs0": dict(n_obstacles=0),
        "obs3": dict(n_obstacles=3),
        "obs6": dict(n_obstacles=6),
        "obs6_tall": dict(n_obstacles=6, obstacle_height=(0.22, 0.28)),
    },
    # bigger area: same object counts (sparser) and ~same object density (wide is ~2.3x the area)
    "workspace": {
        "std_3c3o": dict(workspace="standard", n_covers=3, n_obstacles=3),
        "wide_3c3o": dict(workspace="wide", n_covers=3, n_obstacles=3),
        "wide_6c6o": dict(workspace="wide", n_covers=6, n_obstacles=6),
    },
    # task level: target always covered, more covers to choose from
    "covers": {
        "c1": dict(n_covers=1, p_covered=1.0),
        "c3": dict(n_covers=3, p_covered=1.0),
        "c5": dict(n_covers=5, p_covered=1.0, n_obstacles=2),
    },
}


def scenes(suite, n_seeds, seed0=0):
    """[{scene_id, level, seed, scene}] for a named suite."""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; choose from {sorted(SUITES)}")
    out = []
    for level, kw in SUITES[suite].items():
        params = SceneParams(**kw).to_dict()
        for seed in range(seed0, seed0 + n_seeds):
            out.append({"scene_id": f"{level}/s{seed}", "level": level, "seed": seed, "scene": params})
    return out


def check(entries):
    """Compile every scene; keep feasible ones and attach their features."""
    from search.scene_gen import make_scene
    kept, dropped = [], []
    for e in entries:
        try:
            _, _, info = make_scene(e["seed"], params=SceneParams.from_dict(e["scene"]))
        except RuntimeError as err:
            dropped.append((e["scene_id"], str(err)))
            continue
        e["features"] = {"target_type": "covered" if info.target_cover else "open",
                         "n_covers": len(info.covers), "n_obstacles": len(info.obstacles)}
        kept.append(e)
    return kept, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--seeds", type=int, default=30, help="scenes per level")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="generate every scene, drop infeasible ones")
    ap.add_argument("--out", help="manifest JSON path")
    args = ap.parse_args()

    if args.list or not args.suite:
        for name, levels in SUITES.items():
            print(f"{name}:")
            for level, kw in levels.items():
                print(f"  {level:12s} {kw}")
        return
    entries = scenes(args.suite, args.seeds, args.seed0)
    if args.check:
        t0 = time.time()
        entries, dropped = check(entries)
        for sid, err in dropped:
            print(f"dropped {sid}: {err}")
        print(f"{len(entries)} feasible scenes ({time.time() - t0:.0f} s)")
    manifest = {"suite": args.suite, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "scenes": entries}
    out = args.out or f"results/{args.suite}_suite.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"wrote {out} ({len(entries)} scenes)")


if __name__ == "__main__":
    main()

"""Train the association planner's memory for the live demo: all four targets, one shared memory.

No new logic: runs run.py's experiment loop with only the "learn" variant, under the demo's scene
settings (viz_transfer.demo_scene_settings: placements mostly "under" a same-zone hider or "beside"
a same-zone object, 15 % random; 45 deg wrist camera). Phases run one after another into the same
--out folder, so every phase continues the same memory.json.

Usage (repository root, libero env active, GPU power fix applied):
  python -m assoc_search.train_demo --start assoc_search/out/viz_under/memory.json \\
      --phases pen:10 fork:15 spoon:15 --out assoc_search/out/demo_train
"""
import argparse
import os
import shutil
import sys

from assoc_search import run as R                     # semantic scenes (before the env is built)
from assoc_search.viz_transfer import demo_scene_settings

SEED0 = {"eraser": 6000, "pen": 7000, "fork": 8000, "spoon": 9000}     # fresh scenes per target


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=None, help="memory.json to continue from")
    ap.add_argument("--phases", nargs="+", default=["pen:10", "fork:15", "spoon:15"], help="target:episodes ...")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    demo_scene_settings()
    os.makedirs(args.out, exist_ok=True)
    mem = os.path.join(args.out, "memory.json")
    if args.start and not os.path.exists(mem):
        shutil.copy(args.start, mem)
    for phase in args.phases:
        target, n = phase.split(":")
        sys.argv = ["run", "--episodes", n, "--seed0", str(SEED0[target]), "--target", target,
                    "--variants", "learn", "--mean", "--out", args.out]
        print(f"=== phase {target}: {n} episodes", flush=True)
        R.main()


if __name__ == "__main__":
    main()

"""Demo: greedy vs the trained weighted planner on the same scene, as videos and/or live windows.

  python -m assoc_search.demo                          # seed 1028 (fork under the bowl) -> 2 mp4s
  python -m assoc_search.demo --seed 1003 --view       # also watch live (MuJoCo + planner window)
  python -m assoc_search.demo --view --no-video        # live only
  python -m assoc_search.demo --scene shelf --seed 209 --memory assoc_search/pretrained/shelf_fork_memory.json

The weighted planner uses the posterior mean of a trained memory (default: pretrained/fork_memory.json,
the finds from a 30-episode fork run, seeds 1000-1029). Those seeds are in its training data, so this
is a demonstration of the trained behaviour, not a held-out test; use seeds >= 1030 for unseen scenes,
and assoc_search.run + analyze for the actual comparison.

Videos: <out>/seed<seed>_<target>_<variant>.mp4, H.264 if ffmpeg is installed.
"""
import argparse
import os
import shutil
import subprocess

from libero_env import config as C
from assoc_search import run as R                      # sets up semantic scenes before the env is built
from assoc_search.memory import AssociationMemory

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1028)
    ap.add_argument("--target", default="fork")
    ap.add_argument("--memory", default=os.path.join(HERE, "pretrained", "fork_memory.json"))
    ap.add_argument("--variants", default="greedy,learn", help="any of greedy, learn, oracle, greedy_orig")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "videos"))
    ap.add_argument("--view", action="store_true", help="show the sim live (MuJoCo window + planner window)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--scene", default="table", choices=("table", "shelf"))
    ap.add_argument("--preset", default="medium", help="shelf difficulty")
    args = ap.parse_args()

    C.TARGET_MODE = args.target
    C.LIVE_VIEW = args.view
    memory = AssociationMemory(args.memory)
    os.makedirs(args.out, exist_ok=True)
    env = R.make_scene_env(args.scene, args.seed, args.target, args.preset)
    for variant in args.variants.split(","):
        env.reset(args.seed)
        tag = "shelf_" if args.scene == "shelf" else ""
        out = os.path.join(args.out, f"{tag}seed{args.seed}_{args.target}_{variant}.mp4")
        raw = None if args.no_video else out + ".raw.mp4"
        rec, _ = R.run_episode(env, variant, args.seed, memory, mean=True, video=raw, scene=args.scene)
        t = rec["found_at_s"] if rec["found"] else rec["sim_time_s"]
        print(f"{variant:8s} {'found' if rec['found'] else 'NOT found'} at {t:.1f} s (sim), "
              f"{rec['lifts']} lifts, {rec['actions']} actions; truly {rec['true_relation']} {rec['true_anchor']}",
              flush=True)
        if raw:
            if shutil.which("ffmpeg"):                  # mp4v -> H.264, so it plays in browsers and slides
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264",
                                "-pix_fmt", "yuv420p", out], check=True)
                os.remove(raw)
            else:
                os.replace(raw, out)
            print(f"         video: {out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()

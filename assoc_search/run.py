"""Learning experiment: greedy vs the weighted planner that learns associations, on the same scenes.

Every variant runs every episode on the same seed (same scene, same target, same view samples),
so results are paired. Scenes are semantic (libero_env/world_model.py: targets under, behind
or beside objects, following a hidden "common sense" table) with a limited target sensing
range (config.use_semantic_scenes).

Variants
  greedy     GreedyPlanner with the lift fixes (peek after a lift, one grasp retry); no knowledge
  learn      WeightedPlanner; weights from the association memory, updated after every find
             (Thompson draw per episode unless --mean)
  scratch    like learn, but with its own memory that never starts from --memory: with --memory
             given, "learn" vs "scratch" measures what transfer from another target is worth
  strong     like learn (starts from --memory), with stronger transfer: 6 pseudo-finds instead of
             2, and two-hop links counted fully (BETA 1) instead of half
  oracle     WeightedPlanner with the TRUE placement table (ground truth): the best these weights
             can do. Reference only; it reads world_model.py, which a real robot cannot.
  greedy_orig  the original greedy (no lift fixes), for reference

Usage (repository root, libero env active):
  python -m assoc_search.run --episodes 20 --out results/fork20 --target fork
  python -m assoc_search.run --episodes 40 --out results/rot40              # targets rotate by seed
  python -m assoc_search.run --episodes 20 --out results/spoon_transfer --target spoon \\
      --memory results/fork20/memory.json --variants greedy,learn          # start from fork's memory

Output (--out DIR):
  episodes.jsonl   one line per (variant, episode): times, actions, lifts, what was found where
  memory.json      the learner's finds (what it has learned); resumable
  scratch_memory.json, strong_memory.json   the other learners' finds
A run can be resumed: (variant, seed) pairs already in episodes.jsonl are skipped, and the
learner's memory is reloaded from memory.json.
"""
import argparse
import json
import os
import time

import numpy as np

from libero_env import config as C

C.use_semantic_scenes()                                   # before the env is built

from assoc_search.memory import OTHER, AssociationMemory  # noqa: E402
from assoc_search.planner import WeightedPlanner  # noqa: E402
from greedy_search.planner import VIDEO_FPS, GreedyPlanner, _VideoStream  # noqa: E402
from libero_env.search_env import make_env                # noqa: E402
from shelf_search.planner import ShelfGreedy, ShelfWeighted  # noqa: E402

MAX_ACTIONS = 40


def make_scene_env(scene, seed, target=None, preset="medium"):
    """The table scene (libero_env, semantic) or the shelf (shelf_env, target fixed to `target` if given)."""
    if scene == "shelf":
        from shelf_env.env import make_env as make_shelf_env
        from shelf_env.params import ShelfParams
        return make_shelf_env(seed, ShelfParams.preset(preset, **({"targets": (target,)} if target else {})))
    return make_env(seed)


def oracle_weights(target):
    """The true placement table as planner weights (ground truth; reference variant only)."""
    from libero_env.world_model import EPS, TRUTH
    rows = TRUTH.get(target, [])
    z = sum(w for _, _, w in rows)
    out = {(r, c): (1 - EPS) * w / z for r, c, w in rows}
    out[OTHER] = EPS
    return out


def run_episode(env, variant, seed, memory, mean, record=False, video=None, scene="table"):
    """memory: the AssociationMemory this variant learns from (None for greedy / oracle).
    video: write an mp4 of the search to this path (wrist | side | planner map, 2x real time)."""
    record = record or video is not None
    shelf = scene == "shelf"
    if shelf and variant == "oracle":
        raise ValueError("oracle needs the table's hidden placement table; not available on the shelf")
    target = env.target_spec()["category"] if shelf else C.TARGET
    rng = np.random.default_rng(seed)                     # same view samples for every variant
    kw = dict(record=record, peek=variant != "greedy_orig", retry=variant != "greedy_orig", max_actions=MAX_ACTIONS)
    weights = None
    if variant in ("greedy", "greedy_orig"):
        planner = (ShelfGreedy if shelf else GreedyPlanner)(env, rng, **kw)
    else:
        weights = oracle_weights(target) if variant == "oracle" else \
            memory.weights(target, rng=None if mean else np.random.default_rng([seed, 7]))
        planner = (ShelfWeighted if shelf else WeightedPlanner)(env, rng, weights, **kw)
    if video:
        planner.frames = _VideoStream(video)               # frames go straight to disk
    t0 = time.time()
    try:
        res = planner.run()
    finally:
        if video:
            for _ in range(2 * VIDEO_FPS):                 # hold the last frame for 2 s
                planner.frames.append(planner._frame())
            planner.frames.close()
    res["wall_time_s"] = round(time.time() - t0, 1)

    # what the robot itself concludes about where the target was (perception only)
    rel = planner.relation_of_find() if isinstance(planner, WeightedPlanner) else None

    if shelf:                                             # scoring only, after the search
        gt = env.ground_truth()
        true_rel, anchor = gt["mode"], gt["cover"].rsplit("_", 1)[0] if gt["cover"] else None
    else:
        from libero_env.ground_truth import get_ground_truth
        gt = get_ground_truth(env)
        true_rel = gt["relation"]
        anchor = gt["objects"][gt["hider_id"]]["category"] if gt["hider_id"] else None
    rec = {"variant": variant, "seed": seed, "target": target, **res,
           "true_relation": true_rel, "true_anchor": anchor,
           "found_as": [[r, c, round(w, 2)] for r, c, _, w in rel] if rel else None}
    if weights is not None:
        top = sorted(weights.items(), key=lambda kv: -kv[1])[:4]
        rec["top_weights"] = [[f"{s[0]}:{s[1]}" if s != OTHER else "other", round(w, 3)] for s, w in top]
    return rec, rel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=1000, help="first scene seed")
    ap.add_argument("--target", default=None, help="fix the target (fork, spoon, pen, eraser); default: rotate by seed")
    ap.add_argument("--variants", default="greedy,learn,oracle")
    ap.add_argument("--out", required=True)
    ap.add_argument("--memory", default=None, help="start the learner from this memory.json (e.g. another target's)")
    ap.add_argument("--mean", action="store_true", help="use the posterior mean instead of Thompson draws")
    ap.add_argument("--view", action="store_true", help="show the sim live in a MuJoCo window (slower)")
    ap.add_argument("--scene", default="table", choices=("table", "shelf"), help="shelf: shelf_env (looks and lifts)")
    ap.add_argument("--preset", default="medium", help="shelf difficulty: easy, medium, hard")
    args = ap.parse_args()
    C.LIVE_VIEW = args.view

    if args.target:
        C.TARGET_MODE = args.target
    os.makedirs(args.out, exist_ok=True)
    ep_path, mem_path = os.path.join(args.out, "episodes.jsonl"), os.path.join(args.out, "memory.json")
    done = set()
    if os.path.exists(ep_path):
        with open(ep_path) as f:
            done = {(r["variant"], r["seed"]) for r in map(json.loads, f)}
    memory = AssociationMemory(mem_path if os.path.exists(mem_path) else args.memory)
    memory.path = mem_path
    scratch = AssociationMemory(os.path.join(args.out, "scratch_memory.json"))
    strong_path = os.path.join(args.out, "strong_memory.json")
    strong = AssociationMemory(strong_path if os.path.exists(strong_path) else args.memory, transfer=6.0, beta=1.0)
    strong.path = strong_path
    memories = {"learn": memory, "scratch": scratch, "strong": strong}
    variants = args.variants.split(",")

    env = None
    for k in range(args.episodes):
        seed = args.seed0 + k
        for variant in variants:
            if (variant, seed) in done:
                continue
            if env is None:
                env = make_scene_env(args.scene, seed, args.target, args.preset)
            else:
                env.reset(seed)
            mem = memories.get(variant)
            rec, rel = run_episode(env, variant, seed, mem, args.mean, scene=args.scene)
            rec["episode"] = k
            if mem is not None and rel is not None:
                for r, c, _, w in rel:
                    mem.add_find(rec["target"], r, c, credit=w, seed=seed)
                mem.save()
            with open(ep_path, "a") as f:
                f.write(json.dumps(rec, default=float) + "\n")
            print(f"ep {k:3d} seed {seed} {variant:11s} {rec['target']:6s} found={rec['found']!s:5s} "
                  f"t={rec['found_at_s'] if rec['found'] else rec['sim_time_s']:6.1f}s actions={rec['actions']:2d} "
                  f"lifts={rec['lifts']} true={rec['true_relation']}:{rec['true_anchor']} "
                  f"found_as={rec['found_as']} wall={rec['wall_time_s']}s", flush=True)
    if env is not None:
        env.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Hierarchical search on one scene, with the MuJoCo viewer and the live map.

Loop (search/trial.py):
  1. View planner -> execute (observing at SENSE_HZ) -> update the coverage map -> replan.
       --planner ig      information-gain RRT (ig_rrt.py)
       --planner random  random views of POSSIBLE cells (baselines.py)
  2. When the view planner is stuck (ig: best branch reveals < IG_MIN_GAIN cells;
     random: RANDOM_STUCK_AFTER views in a row ruled nothing out), the task planner
     (task_planner.py) picks the cover with the most POSSIBLE cells under it per
     second of pick-and-place time, and the manipulator (manipulation.py) parks it
     outside the search region. The belief needs no special update: the cells under
     the cover were POSSIBLE all along; the view model now reads the cover's new pose,
     so those cells become reachable by views. Then back to step 1.
Stops when the target is detected, no POSSIBLE cells remain, nothing is left to
lift (what remains is permanently occluded), --plans or --time-budget is reached.

For many scenes at once (headless, in parallel, with metrics) use search/eval.

Usage (from the repository root):
  python -m search.run_search --seed 3 --truth            # covered target: info-gain + lifting
  python -m search.run_search --seed 5 --planner random
  python -m search.run_search --seed 3 --workspace wide --obstacles 6 --covers 4
  python -m search.run_search --seed 3 --no-lift          # stop when the view planner is stuck
  python -m search.run_search --seed 3 --no-view --no-map --save-map /tmp/map.png --json /tmp/r.json
"""
import argparse
import json
import os

import cv2
import mujoco
import mujoco.viewer

from search import config as C
from search import workspace as W
from search.map_view import MapView
from search.scene_gen import SceneParams
from search.trial import Trial, TrialConfig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--planner", choices=["ig", "random"], default="ig")
    ap.add_argument("--planner-seed", type=int, default=None, help="planner RNG seed (default: same as --seed)")
    ap.add_argument("--plans", type=int, default=40, help="max view plan/execute iterations")
    ap.add_argument("--time-budget", type=float, default=float("inf"), help="s of sim time")
    ap.add_argument("--no-lift", action="store_true", help="never lift covers")
    ap.add_argument("--workspace", choices=sorted(W.WORKSPACES), default="standard")
    ap.add_argument("--covers", type=int, default=C.N_COVERS)
    ap.add_argument("--obstacles", type=int, default=C.N_OBSTACLES)
    ap.add_argument("--p-covered", type=float, default=C.P_TARGET_COVERED)
    ap.add_argument("--oracle", action="store_true", help="also estimate the oracle time")
    ap.add_argument("--no-view", action="store_true", help="no MuJoCo viewer (runs faster than real time)")
    ap.add_argument("--no-map", action="store_true", help="no live map window")
    ap.add_argument("--truth", action="store_true", help="draw the true target on the map (debug)")
    ap.add_argument("--save-map", metavar="PNG", help="write the final map image")
    ap.add_argument("--record", metavar="DIR", help="write scene.mp4 (viewer camera) and map.mp4 to DIR")
    ap.add_argument("--json", metavar="FILE", help="write the trial metrics as JSON")
    args = ap.parse_args()

    cfg = TrialConfig(seed=args.seed, planner=args.planner, planner_seed=args.planner_seed,
                      lift=not args.no_lift, max_plans=args.plans, time_budget=args.time_budget,
                      oracle=args.oracle,
                      scene=SceneParams(n_covers=args.covers, n_obstacles=args.obstacles,
                                        p_covered=args.p_covered, workspace=args.workspace))
    show_map = not args.no_map
    trial = Trial(cfg, want_rgb=show_map)
    model, world, info = trial.model, trial.world, trial.info
    print(info.summary(), "\n")
    trial.log = print

    mapv = MapView(model, trial.grid, info, show_truth=args.truth, window=show_map) \
        if (show_map or args.save_map or args.record) else None
    viewer = None if args.no_view else mujoco.viewer.launch_passive(model, world)
    trial.attach_viewer(viewer)
    st = {"img": None}

    rec = None
    if args.record:                                           # one frame per observation = real-time video
        os.makedirs(args.record, exist_ok=True)
        Wd, Ht = 1280, 720
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, Wd)
        model.vis.global_.offheight = max(model.vis.global_.offheight, Ht)
        rec = {"r": mujoco.Renderer(model, Ht, Wd), "scene": None, "map": None,
               "cam": mujoco.MjvCamera(), "fourcc": cv2.VideoWriter_fourcc(*"mp4v")}
        mujoco.mjv_defaultFreeCamera(model, rec["cam"])

    def record(d):
        if rec is None:
            return
        cam = viewer.cam if viewer is not None else rec["cam"]   # follow the viewer's camera
        rec["r"].update_scene(d, camera=cam)
        frame = cv2.cvtColor(rec["r"].render(), cv2.COLOR_RGB2BGR)
        for key, img in (("scene", frame), ("map", st["img"])):
            if img is None:
                continue
            if rec[key] is None:
                path = os.path.join(args.record, f"{key}.mp4")
                rec[key] = cv2.VideoWriter(path, rec["fourcc"], C.SENSE_HZ, (img.shape[1], img.shape[0]))
            rec[key].write(img)

    def on_observe(tr, d, obs):
        if mapv is not None:
            st["img"] = mapv.draw(d, obs, [f"{args.planner}  plan {tr.n_plans}  lifts {tr.n_lifts}"
                                           f"   sim time {d.time:.1f} s", tr.status])
        record(d)
        return mapv is not None and mapv.quit

    trial.on_observe = on_observe
    trial.should_stop = lambda: (mapv is not None and mapv.quit) or (viewer is not None and not viewer.is_running())
    if mapv is not None:
        trial.on_plan, trial.on_task = mapv.set_plan, mapv.set_task

    res = trial.run()

    where = f"under {info.target_cover}" if info.target_cover else "in the open"
    found = f"FOUND at {res.found_at:.1f} s sim" if res.found else "NOT FOUND"
    reason = res.end_reason + (f": {res.end_detail}" if res.end_detail else "")
    print(f"\n[{args.planner}] {found} ({reason})"
          f"\n  view plans {res.n_view_plans} | covers lifted {res.n_lifts} | sim time {res.sim_time:.1f} s"
          f" | planning time: views {res.view_plan_wall:.1f} s, tasks {res.task_plan_wall:.1f} s"
          f" | ruled out {100 * res.frac_ruled_out:.1f}% | target was {where}")
    if res.oracle_time_est is not None:
        print(f"  oracle estimate {res.oracle_time_est:.1f} s")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(res.to_dict(), f, indent=1)
        print(f"wrote {args.json}")
    if args.save_map and st["img"] is not None:
        cv2.imwrite(args.save_map, st["img"])
        print(f"wrote {args.save_map}")
    if rec is not None:                                       # close videos before waiting on the viewer
        for _ in range(int(2 * C.SENSE_HZ)):                  # hold the final frame for 2 s
            record(world)
        for key in ("scene", "map"):
            if rec[key] is not None:
                rec[key].release()
        rec["r"].close()
        print(f"wrote {args.record}/scene.mp4 and {args.record}/map.mp4")
    if viewer is not None:                                    # keep windows up until the viewer is closed
        while viewer.is_running() and not (mapv is not None and mapv.quit):
            viewer.sync()
            if mapv is not None and show_map:
                st["img"] = mapv.draw(world, None, [f"finished: {reason}", "close the viewer to exit"])
            cv2.waitKey(30)
        viewer.close()
    trial.close()


if __name__ == "__main__":
    main()

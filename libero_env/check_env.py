"""Acceptance checks for the search scene. Uses ground truth, so it is a test, not a planner.

For each seed:
  1. layout: zone labels match poses and the configured zones; footprints stay on
     their side of the midline; centres within reach; same seed -> same layout.
  2. hidden at start: target pixels in the default wrist view (and the side view).
  3. hidden up close: the arm moves the wrist camera over the hider; still 0 target pixels.
  4. lift: the hider is teleported away; the target must now be visible in the wrist
     camera, and the camera model must agree with the image: the target's position
     projected with K and T_world_cam lands on its mask, and the measured depth
     matches its distance.
Then: different seeds give different layouts.

Usage (from the repository root, in the `libero` conda env):
  python -m libero_env.check_env               # 8 seeds
  python -m libero_env.check_env --seeds 5
"""
import argparse
import sys

import numpy as np

from libero_env import config as C
from libero_env import scene
from libero_env.ground_truth import footprint_rects, get_ground_truth, target_pixels
from libero_env.search_env import make_env

MIN_VISIBLE_PX = 20                 # target counts as visible at >= this many pixels (256 x 256 image)
VIEW_HEIGHT = 0.30                  # m, wrist camera height above the table when looking at the hider


def move_camera_over(env, xy, height=VIEW_HEIGHT, steps=150):
    """Drive the end effector (OSC delta actions) until the wrist camera is above xy. Returns final xy error (m)."""
    err = np.inf
    for _ in range(steps):
        cam = env.get_wrist_rgbd()[3][:3, 3]
        delta = np.array([xy[0] - cam[0], xy[1] - cam[1], C.TABLE_Z + height - cam[2]])   # camera moves with the hand
        err = np.linalg.norm(delta[:2])
        if np.linalg.norm(delta) < 0.005:
            break
        env.step(np.r_[np.clip(delta / 0.05, -1, 1), 0, 0, 0, -1])
    return err


def project(K, T_world_cam, p):
    pc = np.linalg.inv(T_world_cam) @ np.r_[p, 1.0]
    uv = K @ pc[:3]
    return uv[:2] / uv[2], pc[2]


def target_mask(env):
    obs = env._observe()
    ids = list(env._env.env.model.instances_to_ids.keys())
    return (obs[f"{C.WRIST_CAMERA}_segmentation_instance"][::-1, :, 0] == ids.index(scene.target_id()) + 1)


def check_seed(env, seed):
    env.reset(seed)
    gt = get_ground_truth(env)
    obs_cfg = scene.obstacles()
    r = {"seed": seed, "hider": gt["hider_id"]}

    # 1. layout
    zone_ok = all(gt["objects"][n]["zone"] == z for n, (_, z) in obs_cfg.items())
    side_ok = all(np.all(np.sign(rect.corners()[:, 1]) == (1 if obs_cfg[n][1] == "left" else -1))
                  for n, rect in footprint_rects(env).items())
    reach_ok = all(np.linalg.norm(o["pos"][:2] - C.ROBOT_BASE_XY) <= C.REACH + 0.05 for o in gt["objects"].values())
    r["layout_ok"] = zone_ok and side_ok and reach_ok
    r["poses"] = np.array([o["pos"] for o in gt["objects"].values()])

    # 2. default views
    r["px_wrist_start"] = target_pixels(env)
    r["px_side_start"] = target_pixels(env, C.SIDE_CAMERA)

    # 3. look straight at the hider
    hider_xy = gt["objects"][gt["hider_id"]]["pos"][:2]
    r["cam_err"] = move_camera_over(env, hider_xy)
    r["px_over_hider"] = target_pixels(env)

    # 4. lift the hider (teleport it far away) and look again
    env._set_free_joint(gt["hider_id"], [3.0, 3.0, 0.5], [1, 0, 0, 0])
    env._env.sim.forward()
    r["px_lifted"] = target_pixels(env)
    _, depth, K, T = env.get_wrist_rgbd()
    mask = target_mask(env)
    p = get_ground_truth(env)["objects"][scene.target_id()]["pos"]
    uv, z = project(K, T, p)
    if mask.any():
        vs, us = np.nonzero(mask)
        r["proj_err_px"] = float(np.min(np.hypot(us - uv[0], vs - uv[1])))    # 0 if it lands on the mask
        r["depth_err_m"] = float(abs(np.median(depth[mask]) - z))
    else:
        r["proj_err_px"] = r["depth_err_m"] = np.nan
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    args = ap.parse_args()

    env = make_env(0, segmentation=True)
    rows = []
    print(f"{'seed':>4} {'hider':20s} {'layout':6s} {'wrist0':>6} {'side0':>6} {'over':>5} {'lifted':>6} {'proj':>5} {'depth':>6}")
    for seed in range(args.seeds):
        r = check_seed(env, seed)
        rows.append(r)
        print(f"{seed:4d} {r['hider']:20s} {'ok' if r['layout_ok'] else 'FAIL':6s} {r['px_wrist_start']:6d} "
              f"{r['px_side_start']:6d} {r['px_over_hider']:5d} {r['px_lifted']:6d} "
              f"{r['proj_err_px']:5.1f} {r['depth_err_m']:6.3f}")

    # determinism and variety
    a = check_seed(env, 3)["poses"]
    same_seed = np.allclose(a, rows[3]["poses"], atol=1e-3) if len(rows) > 3 else True
    distinct = all(np.abs(rows[i]["poses"] - rows[j]["poses"]).max() > 0.01
                   for i in range(len(rows)) for j in range(i))
    env.close()

    n = len(rows)
    hidden_start = sum(r["px_wrist_start"] == 0 for r in rows)
    checks = [
        ("zone labels / sides / reach correct for every seed", all(r["layout_ok"] for r in rows)),
        ("same seed gives the same layout", same_seed),
        ("different seeds give different layouts", distinct),
        (f"target hidden in default wrist view in most seeds ({hidden_start}/{n})", hidden_start > n / 2),
        ("target hidden with the camera right over the hider (all seeds)", all(r["px_over_hider"] == 0 for r in rows)),
        (f"target visible after lifting the hider (>= {MIN_VISIBLE_PX} px, all seeds)",
         all(r["px_lifted"] >= MIN_VISIBLE_PX for r in rows)),
        ("projected target lands on its mask (<= 3 px) and depth matches (<= 1.5 cm)",
         all(r["proj_err_px"] <= 3 and r["depth_err_m"] <= 0.015 for r in rows)),
    ]
    print()
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print(f"side view: target hidden in {sum(r['px_side_start'] == 0 for r in rows)}/{n} seeds (not required)")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()

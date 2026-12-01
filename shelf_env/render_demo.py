"""Render a few shelf scenes: front view, overview, wrist camera; with the ground truth in the caption.

  python -m shelf_env.render_demo                          # seeds 0-3, medium -> shelf_env/out/
  python -m shelf_env.render_demo --preset hard --seeds 0 1 2 --truth   # mark the target in red

--truth draws the target's outline (projected box) on the front view, for checking layouts.
"""
import argparse
import os
import time

import cv2
import mujoco
import numpy as np

from shelf_env.env import ShelfEnv
from shelf_env.params import ShelfParams

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def visual_only():
    """Render option showing only visual geoms (group 1), like robosuite's own cameras. MuJoCo's
    default also draws group 0: the robot's collision shapes, which robosuite colours green."""
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = 1
    return opt


def free_cam(lookat, distance, azimuth, elevation):
    c = mujoco.MjvCamera()
    c.lookat[:], c.distance, c.azimuth, c.elevation = lookat, distance, azimuth, elevation
    return c


def project(cam_pos, R_cam, fovy, W, H, P):
    """World points (N, 3) -> pixels, for a MuJoCo camera with rotation R_cam (looks along -z)."""
    local = (P - cam_pos) @ R_cam
    f = 0.5 * H / np.tan(np.deg2rad(fovy) / 2)
    return np.stack([W / 2 + f * local[:, 0] / -local[:, 2], H / 2 - f * local[:, 1] / -local[:, 2]], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--truth", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    env = ShelfEnv(ShelfParams.preset(args.preset))
    W, H = 640, 480
    for seed in args.seeds:
        t0 = time.time()
        env.reset(seed)
        gt = env.ground_truth()
        rgb, _, _, _ = env.get_wrist_rgbd()           # before creating a MuJoCo renderer (shared GL context)
        m, d = env._m()
        m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, H)
        r = mujoco.Renderer(m, H, W)
        p, g = env.params, env.geom
        mid = np.array([p.front_x + g.depth / 2, p.center_y, 0.9 + g.height / 2])
        front = free_cam(mid, 1.6, -30, -18)              # from the robot side, its left (azimuth 0 = looking along +x)
        vis = visual_only()
        r.update_scene(d, front, scene_option=vis)
        img_front = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        if args.truth:
            box = env.object_box(gt["target"])
            c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
            corners = [[box["center"][0] + c * a * box["half"][0] - s * b * box["half"][1],
                        box["center"][1] + s * a * box["half"][0] + c * b * box["half"][1], z]
                       for a in (-1, 1) for b in (-1, 1) for z in box["z"]]
            scn = mujoco.MjvScene(m, 10)
            mujoco.mjv_updateScene(m, d, mujoco.MjvOption(), None, front, mujoco.mjtCatBit.mjCAT_ALL, scn)
            cam = scn.camera[0]
            fwd, up = np.array(cam.forward), np.array(cam.up)
            Rc = np.column_stack([np.cross(fwd, up), up, -fwd])
            px = project(np.array(cam.pos), Rc, m.vis.global_.fovy, W, H, np.array(corners))
            x0, y0 = px.min(0).astype(int) - 4
            x1, y1 = px.max(0).astype(int) + 4
            cv2.rectangle(img_front, (x0, y0), (x1, y1), (0, 0, 255), 2)
        r.update_scene(d, free_cam(mid, 2.2, 40, -28), scene_option=vis)
        img_over = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        img_wrist = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (H, H))
        r.close()
        row = np.hstack([img_front, img_over, img_wrist])
        cap = (f"seed {seed} [{args.preset}]  target {gt['target']}  level {gt['level']} ({gt['theme']})  {gt['mode']}"
               + (f" {gt['cover']}" if gt["cover"] else "")
               + f"  front-visible {gt['front_visible_frac']:.2f}  direct-reachable {gt.get('target_direct_reachable')}"
               + f"  gaps {', '.join(f'{v * 100:.0f}' for v in gt['gaps'])} cm")
        bar = np.full((36, row.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, cap, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
        path = os.path.join(OUT, f"seed{seed:03d}_{args.preset}.png")
        cv2.imwrite(path, np.vstack([bar, row]))
        print(f"{cap}  ({time.time() - t0:.1f} s, {gt['layout_attempts']} layout draws) -> {path}")
    env.close()


if __name__ == "__main__":
    main()

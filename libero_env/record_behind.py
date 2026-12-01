"""Fork lying just behind a brown cover box: can the wrist camera see it?

After a normal reset for --seed, the cover is turned to face the robot squarely and the
fork is laid flat just behind its far face. The arm then slides the wrist camera, at a
fixed height and its default straight-down angle, in a straight line from in front of the
box to past the fork. Each frame is labelled with the fork's pixel count in the WRIST
image (the simulator's instance mask for that camera stands in for a fork detector).

Usage (from the repository root, in the `libero` conda env):
  python -m libero_env.record_behind --seed 0      # -> demo_out/seed000_behind.mp4
"""
import argparse
import os

import cv2
import numpy as np

from libero_env import config as C
from libero_env import scene
from libero_env.ground_truth import footprint_rects, target_pixels
from libero_env.search_env import _qmul, make_env

HERE = os.path.dirname(os.path.abspath(__file__))
HEIGHT = 0.30                       # m, camera height above the table
GAP = 0.012                         # m, fork edge to the box's far face
VISIBLE_PX = 20                     # fork pixels to call it visible (256 x 256)


def place_fork_behind(env, cover):
    """Turn `cover` to face the robot and lay the fork flat behind it. Returns (fork_xy, unit vector away from the robot)."""
    rect = footprint_rects(env)[cover]
    c = rect.center
    u = (c - np.array(C.ROBOT_BASE_XY)) / np.linalg.norm(c - C.ROBOT_BASE_XY)
    yaw = np.arctan2(u[1], u[0])
    d = env._m()[1]

    body = env._body_id(cover)
    q = _qmul([np.cos((yaw - rect.yaw) / 2), 0, 0, np.sin((yaw - rect.yaw) / 2)], d.xquat[body])
    env._set_free_joint(cover, d.xpos[body] + [0, 0, 0.002], q)

    tid = scene.target_id()
    fp = env._footprints[tid]
    fork_xy = c + u * (C.COVER_HALF + GAP + fp.half[0])
    t_yaw = yaw - env._layout.poses[tid][1]                     # fork's long side parallel to the box face
    q = _qmul([np.cos(t_yaw / 2), 0, 0, np.sin(t_yaw / 2)], d.xquat[env._body_id(tid)])
    env._set_free_joint(tid, [*fork_xy, C.TABLE_Z - fp.z_low + 0.001], q)
    env._env.sim.forward()
    for _ in range(5):
        env.step(C.IDLE_ACTION)
    return fork_xy, u


def render(env, caption):
    px = target_pixels(env)
    img = np.hstack([env.get_wrist_rgbd()[0], env.get_side_rgb()])[:, :, ::-1].copy()
    w = img.shape[1] // 2
    cv2.putText(img, "wrist camera", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, "side (context only)", (w + 6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, caption, (6, img.shape[0] - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    txt, col = (f"fork VISIBLE ({px} px)", (80, 255, 80)) if px >= VISIBLE_PX else (f"fork hidden ({px} px)", (80, 80, 255))
    cv2.putText(img, txt, (6, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    return img, px


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cover", default="search_cover_1")
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()
    out = os.path.join(HERE, "demo_out", f"seed{args.seed:03d}_behind.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    env = make_env(args.seed, segmentation=True)
    fork_xy, u = place_fork_behind(env, args.cover)

    # straight line over the box and fork, camera looking straight down at fixed height
    start, end = fork_xy - 0.30 * u, fork_xy + 0.08 * u
    frames, log = [], []
    for k, s in enumerate(np.linspace(0, 1, 6)):
        goal = np.r_[start + s * (end - start), C.TABLE_Z + HEIGHT]
        for _ in range(40):
            cam = env.get_wrist_rgbd()[3][:3, 3]
            dist = np.dot(cam[:2] - fork_xy, u) * 100                  # cm, + = past the fork
            img, px = render(env, f"camera {abs(dist):.0f} cm {'past' if dist > 0 else 'in front of'} the fork, 30 cm up")
            frames.append(img)
            if np.linalg.norm(goal - cam) < 0.01:
                break
            env.step(np.r_[np.clip((goal - cam) / 0.05, -0.4, 0.4), 0, 0, 0, -1])
        frames += [img] * (args.fps // 2)
        log.append((dist, px))
        print(f"camera {dist:+5.0f} cm along the line (0 = over the fork): fork {px:4d} px "
              f"{'VISIBLE' if px >= VISIBLE_PX else 'hidden'}")

    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    env.close()
    print(f"wrote {out} ({len(frames) / args.fps:.0f} s)")


if __name__ == "__main__":
    main()

"""Record a video of one seed: the arm sweeps the wrist camera over both zones, stops
over the hiding obstacle, and the hider is lifted (teleported up) to reveal the target.

This is a scripted demo, not a planner: it reads the hider from ground truth.
Frames are side view | wrist RGB | wrist depth, side by side.

Usage (from the repository root, in the `libero` conda env):
  python -m libero_env.record_video                    # seed 3 -> libero_env/demo_out/seed003.mp4
  python -m libero_env.record_video --seed 7 --fps 20
"""
import argparse
import os

import cv2
import numpy as np

from libero_env import config as C
from libero_env.ground_truth import get_ground_truth
from libero_env.search_env import make_env

HERE = os.path.dirname(os.path.abspath(__file__))
HEIGHT = 0.30                       # m, wrist camera height above the table while sweeping


def frame(env, caption):
    rgb, depth, _, _ = env.get_wrist_rgbd()
    side = env.get_side_rgb()
    d = np.clip(depth / 0.6, 0, 1)
    depth_vis = cv2.applyColorMap((255 * (1 - d)).astype(np.uint8), cv2.COLORMAP_JET)
    img = np.hstack([side[:, :, ::-1], rgb[:, :, ::-1], depth_vis])
    for i, label in enumerate(["side", "wrist RGB", "wrist depth"]):
        cv2.putText(img, label, (i * side.shape[1] + 6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, caption, (6, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


def fly_to(env, xy, frames, caption, steps=80):
    """Move the wrist camera above xy with OSC delta actions, saving a frame each step."""
    for _ in range(steps):
        cam = env.get_wrist_rgbd()[3][:3, 3]
        delta = np.array([xy[0] - cam[0], xy[1] - cam[1], C.TABLE_Z + HEIGHT - cam[2]])
        frames.append(frame(env, caption))
        if np.linalg.norm(delta) < 0.01:
            break
        env.step(np.r_[np.clip(delta / 0.05, -0.6, 0.6), 0, 0, 0, -1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(HERE, "demo_out", f"seed{args.seed:03d}.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    env = make_env(args.seed)
    gt = get_ground_truth(env)
    hider = gt["hider_id"]
    hider_pos = gt["objects"][hider]["pos"]

    frames = [frame(env, "start") for _ in range(args.fps)]
    for xy, caption in [((0.0, 0.22), "sweep: left zone"), ((-0.2, 0.22), "sweep: left zone"),
                        ((-0.2, -0.22), "sweep: right zone"), ((0.0, -0.22), "sweep: right zone"),
                        (hider_pos[:2], f"over {hider}")]:
        fly_to(env, xy, frames, caption)
    frames += [frame(env, f"over {hider}: target hidden") for _ in range(args.fps)]

    # lift the hider straight up (teleport, no physics) to reveal the target
    m, d = env._m()
    j = m.body_jntadr[env._body_id(hider)]
    a = m.jnt_qposadr[j]
    for k in range(2 * args.fps):
        d.qpos[a + 2] = hider_pos[2] + 0.25 * min(1.0, (k + 1) / args.fps)   # 25 cm over one second, then hold
        env._env.sim.forward()
        frames.append(frame(env, f"{hider} lifted: {gt['target_id']} visible"))

    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    env.close()
    print(f"wrote {out}: {len(frames)} frames, {len(frames) / args.fps:.1f} s, target under {hider}")


if __name__ == "__main__":
    main()

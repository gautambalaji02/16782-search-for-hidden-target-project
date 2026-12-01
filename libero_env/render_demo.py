"""Reset with a few seeds and save the wrist (RGB + depth) and side images.

Usage (from the repository root, in the `libero` conda env):
  python -m libero_env.render_demo                    # seeds 0 1 2 3
  python -m libero_env.render_demo --seeds 5 6 --res 480 640 --out /tmp/demo
"""
import argparse
import os

import cv2
import numpy as np

from libero_env.ground_truth import get_ground_truth
from libero_env.search_env import make_env

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--res", type=int, nargs=2, default=[256, 256], metavar=("H", "W"), help="wrist camera resolution")
    ap.add_argument("--out", default=os.path.join(HERE, "demo_out"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    env = make_env(args.seeds[0], wrist_res=tuple(args.res))
    for i, seed in enumerate(args.seeds):
        if i:
            env.reset(seed)
        rgb, depth, K, T = env.get_wrist_rgbd()
        side = env.get_side_rgb()
        d = np.clip(depth / 0.6, 0, 1)                                   # 0..0.6 m -> colour map
        depth_vis = cv2.applyColorMap((255 * (1 - d)).astype(np.uint8), cv2.COLORMAP_JET)
        cv2.imwrite(os.path.join(args.out, f"seed{seed:03d}_wrist_rgb.png"), rgb[:, :, ::-1])
        cv2.imwrite(os.path.join(args.out, f"seed{seed:03d}_wrist_depth.png"), depth_vis)
        cv2.imwrite(os.path.join(args.out, f"seed{seed:03d}_side_rgb.png"), side[:, :, ::-1])

        gt = get_ground_truth(env)                                       # logging only
        print(f"seed {seed}: target {gt['target_id']} under {gt['hider_id']} "
              f"({gt['objects'][gt['target_id']]['zone']} zone), wrist depth {depth.min():.2f}-{depth.max():.2f} m")
    print(f"images in {args.out}")
    env.close()


if __name__ == "__main__":
    main()

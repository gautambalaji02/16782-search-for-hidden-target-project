"""Record the arm lifting the upside-down bowl off the target (scripted, not a planner).

The gripper turns so its fingers miss the neighbours, comes straight down over the bowl's
centre, and closes on its upper wall. Once both fingers touch the bowl, the environment
attaches it to the gripper (weld-assisted grasp, see SearchEnv._update_grasp), and the
arm lifts it and carries it aside.

Reads the bowl pose from ground truth, so this is a demo. Use a seed where the bowl hides
the target (seed 0 with the current config).

Usage (from the repository root, in the `libero` conda env):
  python -m libero_env.record_lift --seed 0        # -> libero_env/demo_out/seed000_lift.mp4
"""
import argparse
import os

import cv2
import numpy as np

from libero_env.ground_truth import footprint_rects, get_ground_truth
from libero_env.record_video import frame
from libero_env.search_env import make_env

HERE = os.path.dirname(os.path.abspath(__file__))
BOWL = "akita_black_bowl_1"
GRASP_BELOW_TOP = 0.015             # m, fingertip centre below the bowl's top
OPEN, CLOSE = -1.0, 1.0


def move(env, goal, grip, frames, caption, steps=120, tol=0.004, vmax=0.5):
    """Drive the end effector (grip site) to goal with OSC delta actions, one frame per step."""
    eef = env.step([0, 0, 0, 0, 0, 0, grip])["robot0_eef_pos"]
    acc = np.zeros(3)                   # integral term: OSC alone leaves a 1-2 cm steady offset near the base
    for _ in range(steps):
        frames.append(frame(env, caption))
        delta = np.asarray(goal) - eef
        if np.linalg.norm(delta) < tol:
            break
        acc = np.clip(acc + delta, -0.1, 0.1)
        eef = env.step(np.r_[np.clip((delta + 0.15 * acc) / 0.05, -vmax, vmax), 0, 0, 0, grip])["robot0_eef_pos"]
    return eef


def finger_axis_angle(env):
    """Direction (rad, in the table plane) of the line between the two fingertips."""
    d = env._m()[1]
    v = d.body("gripper0_finger_joint1_tip").xpos - d.body("gripper0_finger_joint2_tip").xpos
    return np.arctan2(v[1], v[0])


def turn_fingers(env, angle, grip, frames, caption, steps=80):
    """Yaw the gripper until the fingertip line points along `angle` (mod 180 deg)."""
    for _ in range(steps):
        err = (angle - finger_axis_angle(env) + np.pi / 2) % np.pi - np.pi / 2     # wrap to [-90, 90) deg
        frames.append(frame(env, caption))
        if abs(err) < np.deg2rad(2):
            break
        env.step([0, 0, 0, 0, 0, np.clip(err / 0.5, -0.5, 0.5), grip])


def clear_finger_angle(env, bowl_xy, reach=0.06):
    """Fingertip-line angle (of 12 tried) whose two fingertips are farthest from every neighbour's footprint.

    Fingertips are taken `reach` m either side of the bowl centre; the flat plate is ignored
    (the fingers pass above it).
    """
    rects = [r for n, r in footprint_rects(env).items() if n not in (BOWL, "plate_1")]

    def dist(p, r):                                            # point to oriented rectangle
        c, s = np.cos(r.yaw), np.sin(r.yaw)
        q = np.array([[c, s], [-s, c]]) @ (p - r.center)
        return np.linalg.norm(np.maximum(np.abs(q) - r.half, 0))

    def clearance(a):
        tips = [bowl_xy + sgn * reach * np.array([np.cos(a), np.sin(a)]) for sgn in (1, -1)]
        return min(dist(t, r) for t in tips for r in rects)

    return max(np.linspace(0, np.pi, 12, endpoint=False), key=clearance)


def hold(env, grip, frames, caption, n):
    for _ in range(n):
        env.step([0, 0, 0, 0, 0, 0, grip])
        frames.append(frame(env, caption))


def bowl_top(env):
    """Highest point of the bowl's collision geometry (world z)."""
    m, d = env._m()
    root = env._body_id(BOWL)
    tops = [d.geom_xpos[g][2] + np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g]   # box half-extent along z
            for g in range(m.ngeom)
            if root in (m.geom_bodyid[g], m.body_parentid[m.geom_bodyid[g]])
            and m.geom_type[g] == 6 and (m.geom_contype[g] or m.geom_conaffinity[g])]
    return max(tops)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()
    out = os.path.join(HERE, "demo_out", f"seed{args.seed:03d}_lift.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    env = make_env(args.seed)
    gt = get_ground_truth(env)
    if gt["hider_id"] != BOWL:
        print(f"note: in seed {args.seed} the target is under {gt['hider_id']}, not the bowl")
    bz0 = gt["objects"][BOWL]["pos"][2]
    bx, by = footprint_rects(env)[BOWL].center          # geometric centre; the body origin is ~2 cm off it
    top = bowl_top(env)

    frames = []
    move(env, [bx, by, top + 0.10], OPEN, frames, "approach above bowl")
    turn_fingers(env, clear_finger_angle(env, np.array([bx, by])), OPEN, frames, "turn gripper clear of neighbours")
    move(env, [bx, by, top + 0.10], OPEN, frames, "approach above bowl")
    eef = move(env, [bx, by, top - GRASP_BELOW_TOP], OPEN, frames, "descend", vmax=0.25)
    print(f"grasp height error {(eef[2] - (top - GRASP_BELOW_TOP)) * 100:.1f} cm")
    hold(env, CLOSE, frames, "close gripper", 15)
    print(f"attached: {env.held_object}")
    eef = move(env, [eef[0], eef[1], top + 0.20], CLOSE, frames, "lift (bowl attached to gripper)", vmax=0.3)
    move(env, [eef[0] - 0.12, eef[1], top + 0.20], CLOSE, frames, "carry aside", vmax=0.3)
    hold(env, CLOSE, frames, f"holding bowl: {gt['target_id']} uncovered", args.fps)

    lifted = get_ground_truth(env)["objects"][BOWL]["pos"][2] - bz0
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    env.close()
    print(f"wrote {out}: {len(frames) / args.fps:.1f} s; bowl raised {lifted * 100:.1f} cm "
          f"({'LIFTED' if lifted > 0.10 else 'NOT lifted'})")


if __name__ == "__main__":
    main()

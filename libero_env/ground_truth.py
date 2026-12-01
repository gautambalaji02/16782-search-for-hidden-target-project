"""Ground truth for scoring and logging ONLY. A planner must not import this module.

It reads the simulator directly (object poses, which object is the target, which
obstacle hides it, segmentation masks), which a real robot would not know.
"""
import numpy as np

from libero_env import config as C
from libero_env import scene


def get_ground_truth(env):
    """Current poses and roles of every object in a SearchEnv.

    Returns {
      "seed": int,
      "target_id": str,
      "hider_id": str,                     # obstacle the target was placed under / behind / beside at reset
      "relation": str,                     # "under" | "behind" | "beside"
      "objects": {id: {"category", "role" ("obstacle" | "target"), "pos" (3,), "quat_wxyz" (4,),
                       "zone" ("left" | "right", from the pose: y > 0 is the robot's left)}},
    }
    """
    d = env._m()[1]
    cats = {n: c for n, (c, _) in scene.obstacles().items()}
    cats[scene.target_id()] = C.TARGET
    objs = {}
    for name, cat in cats.items():
        b = env._body_id(name)
        pos = d.xpos[b].copy()
        objs[name] = {"category": cat, "role": "target" if name == scene.target_id() else "obstacle",
                      "pos": pos, "quat_wxyz": d.xquat[b].copy(), "zone": zone_of(pos)}
    return {"seed": env.seed, "target_id": scene.target_id(), "hider_id": env._layout.hider,
            "relation": env._layout.relation, "objects": objs}


def zone_of(pos):
    """Zone from a position: the table's midline is y = 0, the robot's left is +y."""
    return "left" if pos[1] > 0 else "right"


def target_pixels(env, camera=C.WRIST_CAMERA):
    """Number of target pixels in `camera`'s instance mask (env must be built with segmentation=True)."""
    obs = env._observe()
    key = f"{camera}_segmentation_instance"
    if key not in obs:
        raise RuntimeError("build the env with make_env(..., segmentation=True) to count target pixels")
    ids = list(env._env.env.model.instances_to_ids.keys())
    return int(np.sum(obs[key] == ids.index(scene.target_id()) + 1))       # robosuite: instance index + 1, 0 = none


def footprint_rects(env):
    """Current footprint rectangle (scene.Rect) of every obstacle, for checks.

    Uses the object's current yaw relative to its reset orientation, so it is
    only meaningful right after reset (before anything is moved by hand).
    """
    return {name: scene.place_rect(env._footprints[name], *env._layout.poses[name])
            for name in scene.obstacles()}

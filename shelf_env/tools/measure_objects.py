"""Measure every catalog object and target (bounding box of its collision geometry, after the
upside-down pre-rotation) and write shelf_env/assets/object_sizes.json.

The automatic shelf gaps need object heights before the scene exists, so they are measured
once here; re-run after adding objects to config.CATALOG or changing assets.

Usage (from the repository root, in the LIBERO environment):
  python -m shelf_env.tools.measure_objects
"""
import json
import os
import tempfile

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from libero.libero.envs import OffScreenRenderEnv
from libero_env.search_env import SearchEnv
from shelf_env import config as C
from shelf_env import objects  # noqa: F401  (registers the custom objects)
from shelf_env.env import SIZES


def main():
    cats = [c for t in C.CATALOG.values() for c in t] + list(C.TARGETS)
    flip = {c for t in C.CATALOG.values() for c, s in t.items() if s.get("flip")}
    bddl = f"""(define (problem LIBERO_Kitchen_Tabletop_Manipulation)
  (:domain robosuite)
  (:language measure)
    (:regions (drop_region (:target kitchen_table) (:ranges ((-3.0 -3.0 3.0 3.0)))))
  (:fixtures kitchen_table - kitchen_table)
  (:objects
{chr(10).join(f'    {c}_1 - {c}' for c in cats)}
  )
  (:obj_of_interest {cats[0]}_1)
  (:init
{chr(10).join(f'    (On {c}_1 kitchen_table_drop_region)' for c in cats)}
  )
  (:goal (And (On {cats[0]}_1 kitchen_table_drop_region)))
)
"""
    path = os.path.join(tempfile.mkdtemp(), "measure.bddl")
    with open(path, "w") as f:
        f.write(bddl)
    env = SearchEnv((64, 64), (64, 64), segmentation=False)
    env._env = OffScreenRenderEnv(bddl_file_name=path, camera_names=["agentview"], camera_heights=[64], camera_widths=[64])
    env._env.reset()
    sizes = {}
    for c in cats:
        R = np.diag([1.0, -1.0, -1.0]) if c in flip else np.eye(3)
        fp = env._footprint(f"{c}_1", R=R)
        sizes[c] = [round(float(2 * fp.half[0]), 4), round(float(2 * fp.half[1]), 4), round(float(fp.z_high - fp.z_low), 4)]
        print(f"{c:30s} {sizes[c][0] * 100:5.1f} x {sizes[c][1] * 100:5.1f} x {sizes[c][2] * 100:5.1f} cm")
    env._env.close()
    with open(SIZES, "w") as f:
        json.dump(sizes, f, indent=1)
    print("wrote", SIZES)


if __name__ == "__main__":
    main()

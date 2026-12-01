# libero_env — hidden-target search scene in LIBERO

A LIBERO kitchen-table scene for hidden-object search. A fixed Franka Panda with a
wrist (eye-in-hand) RGB-D camera has to find a small target hidden under one of
several objects. The table is split into a **kitchen + groceries** zone and a
**study** zone. This folder is only the environment; the greedy planner lives in
[`../greedy_search/`](../greedy_search/README.md).

## Setup

LIBERO needs Python 3.8, robosuite 1.4.0 and MuJoCo 3.2.3. Nothing is needed
beyond LIBERO's own dependencies.

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ~/LIBERO
conda create -n libero python=3.8.13 && conda activate libero
cd ~/LIBERO && pip install -r requirements.txt && pip install -e .
```

On first import LIBERO asks where to keep datasets. Answer `N` to use the
defaults; they are written to `~/.libero/config.yaml`.

### Rendering (GPU or CPU)

- **GPU (default, fast):** `MUJOCO_GL=egl`.
- **CPU (slow, no GPU involved):** `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa`.

**On the ASUS G14 (hybrid AMD + NVIDIA):** long rendering runs crashed the
laptop twice. Both times the kernel log showed the NVIDIA GPU's PCIe link
dropping (`pciehp: Link Down`, then `Xid 79: GPU has fallen off the bus`)
shortly after the GPU woke from runtime power-saving. Before GPU runs:

1. Plug in the charger. The power profile then switches to performance.
2. Keep the GPU powered for the session. This resets at reboot:
   ```bash
   echo on | sudo tee /sys/bus/pci/devices/0000:01:00.0/power/control
   sudo nvidia-smi -pm 1
   ```

With both in place, every run since has finished with no GPU errors in the
kernel log.

## Run

From the repository root, with the `libero` env active:

```bash
python -m libero_env.render_demo                  # seeds 0-3 -> libero_env/demo_out/*.png
python -m libero_env.check_env                    # acceptance checks (see below)
python -m libero_env.tools.make_assets            # regenerate the custom objects in assets/
```

```python
from libero_env.search_env import make_env

env = make_env(seed=0, wrist_res=(256, 256))       # (height, width); the seed also picks the target
rgb, depth, K, T_world_cam = env.get_wrist_rgbd()  # depth in metres; OpenCV camera frame
obs = env.observe()                                # oracle perception, see below
state = env.step([0, 0, 0.5, 0, 0, 0, -1])         # OSC delta pose + suction (-1 off, +1 on)
env.reset(seed=1)
```

## Scene

Coordinates: the world origin is the table centre, and the table top is at
z = 0.90. +x points away from the robot and +y is the robot's left. The Panda
base is at (-0.66, 0).

| Zone | Objects | Hiders (the target can be put under these) |
|---|---|---|
| Left: kitchen + groceries | plate, ketchup, milk, cookies | black bowl (upside down), ramekin (upside down) |
| Right: study | black book (lying flat), stapler | file box (open bottom), pen stand (upside down) |

**Targets.** The target rotates with the seed (`TARGET_MODE = "rotate"`). To fix
one target instead, set `TARGET_MODE` to its name.

| seed % 4 | Target | Size | Fits under |
|---|---|---|---|
| 0 | fork | 8.5 × 1.1 cm | bowl, file box, pen stand |
| 1 | spoon | 8.4 × 1.7 cm | bowl, file box, pen stand |
| 2 | pen | 13.2 × 1.1 cm | file box |
| 3 | eraser | 5.0 × 2.3 cm | all four hiders |

**Layout per seed.**
- Every object gets a random position and yaw inside its zone. Footprints are oriented rectangles with 3 cm between objects; low objects (the plate and the flat book) only need 2 cm.
- Object centres stay within 0.66 m of the robot base. Straight-down grasps fail beyond about 0.72 m.
- The seed picks one hider the target fits under. Under round hiders the target lies at a random yaw; in the file box it lies lengthwise.
- The bowl, ramekin and pen stand are always upside down, and the book always lies flat (`FLIPPED`, `LAY_FLAT`). Every object stands directly on the table; nothing is stacked.

Ground truth records which hider was chosen and the zone it is in. Zones are
computed from object poses, with the midline at y = 0.

## Semantic scenes (learning experiments)

`config.use_semantic_scenes()` switches two things on. The default stays the original scene.

- **Placement from a hidden "common sense" table** (`world_model.py`). The target is *under* a
  hider, *behind* a tall object (past it, as seen from the robot), or *beside* any object.
  (relation, object) is drawn from `TRUTH[target]`, mixed 15% with uniform over the pairs that
  fit. The other targets lie on the table as plain objects (`ANCHORS`). A placement the robot
  would detect from its start pose is re-drawn. `ground_truth.get_ground_truth()` reports
  `relation` and `hider_id` (the anchor).
- **Sensing range** (`SENSE_RANGE`, 0.36 m). The target is detected, and bare table counts as
  explored, only within this distance of the wrist camera. Other objects are still recognised
  by pixel count. `env.sense_range` exposes it to planners as a sensor spec.

Cameras now render only when the planner observes, not on every physics step. This makes runs
about 2× faster, with no change in behaviour.

## Interface

What a planner may use:

| Call | Returns |
|---|---|
| `step(action)` | Robot state only: joint, end-effector and gripper observations, plus `grasped`. LIBERO's raw observation also includes object poses; those are filtered out. |
| `get_wrist_rgbd()` | Wrist RGB, depth in metres, intrinsics `K`, camera pose `T_world_cam`. Images are upright and the camera frame is OpenCV's (x right, y down, z forward). |
| `observe()` | **Oracle perception** instead of a detector. It returns `detections`, every object with at least 50 pixels in the wrist image (`DETECT_PX`), each with id, category and its true oriented box. Detection uses the simulator's segmentation image, so occluded objects are not detected. It also returns `table_xy`, the world positions of wrist depth pixels that hit bare table. |
| `target_spec()` | The target's category and size. This is part of the task. |
| `get_collision_scene()` | Every obstacle's box. Not the target. **For motion planning only.** |
| `wrist_pose()`, `eef_pos()`, `fingertips()`, `side_camera()` | Robot state and camera calibration. |

`ground_truth.py` (`get_ground_truth`, `target_pixels`, `footprint_rects`) reads
the simulator directly and is for scoring and logging only. A planner must not
import it.

## Grasping (`GRASP_MODE`)

- **`"suction"` (default).** While the suction command is on (last action entry
  > 0), any fingertip contact attaches the object, which then moves rigidly with
  the hand. Off releases it.
  - The fingers stay closed and are drawn as a dark suction cup on a stem. This is display only; the hidden fingertip pads make the contacts.
  - The arm still has to reach the object and touch it.
- **`"two_finger"`.** Both fingers must touch the object, then closing attaches it.

Either way the object is attached by the simulation, not held by friction. A real
friction grasp did not work: the upside-down bowl is a 5.6 g shell wider than the
8 cm gripper. The original MuJoCo planner in this repo lifts its covers the same
way, with a weld.

## Custom objects

`tools/make_assets.py` generates them into `assets/`; the results are committed.
`objects.py` registers them with LIBERO when imported. No LIBERO files are
changed.

| Object | How it is made |
|---|---|
| fork, spoon | Faces copied from LIBERO's `dining_set_utensils.obj`. The fork is scaled by 0.7 so it fits under the bowl. |
| pen, eraser, paper clip, stapler, pen stand, file box | Built from boxes and cylinders. LIBERO has no study objects besides books. |
| search cover | The old generic cover box. Still registered, no longer used. |

Not available in LIBERO, and not built: paper, notebooks.

## Notes

- **Layout code.** LIBERO's own placement cannot randomize yaw or put things
  "under" others. The BDDL file only declares the objects; `scene.py` samples
  the poses from the seed and `search_env.py` moves the objects there after
  LIBERO's reset.
- **Rebuilds.** When the target changes between seeds, the LIBERO scene is
  rebuilt, which takes a few seconds.
- **Older scripts** (`check_env.py`, `record_video.py`, `record_lift.py`,
  `record_behind.py`) were written for earlier versions of the scene and have not
  been re-run since the zone redesign. `record_behind.py` defaults to
  `search_cover_1`, which no longer exists.

## Files

```
config.py          all constants: objects, zones, hiders, targets, grasp mode, cameras
search_env.py      make_env / reset / step / observe / get_wrist_rgbd / get_side_rgb / collision scene
ground_truth.py    scoring and logging only: poses, zones, target, hider, target pixels
scene.py           BDDL writer, footprints, seeded layout and hider choice
objects.py         registers the custom objects with LIBERO
assets/            custom object meshes and XMLs
tools/make_assets.py   regenerates assets/
render_demo.py     wrist RGB, wrist depth and side images for a few seeds
check_env.py, record_*.py   earlier demos and checks (see Notes)
```

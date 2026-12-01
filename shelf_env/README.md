# shelf_env — hidden-target search on a parametric shelf (LIBERO)

A LIBERO scene for hidden-object search on a shelf. The same Franka Panda, wrist RGB-D camera,
OSC controller and simulated suction as [`libero_env`](../libero_env/README.md) stand in front
of a shelf unit. Each level holds one theme of objects, and the target is hidden **under** an
object, **behind** one, or lies in the **open**. Every part of the scene is a parameter, and
the generator checks that the arm can actually reach what it places.

![seed 0](figures/seed000_medium.png)

*Left: front view from the robot's left (the red box marks the target, behind the file box).
Middle: overview. Right: the wrist camera at the start pose.*

## Setup

Same environment as `libero_env` (Python 3.8, robosuite 1.4.0, MuJoCo 3.2.3, LIBERO). On this
machine it lives in `~/venvs/libero38`: `uv` with Python 3.8, `pip install -r requirements.txt`
in `~/LIBERO`, and a `.pth` file pointing at `~/LIBERO`, because LIBERO's editable install does
not make `libero` importable.

```bash
python -m shelf_env.render_demo --seeds 0 1 2 3 --truth     # -> shelf_env/out/seedNNN_medium.png
python -m shelf_env.render_demo --preset hard --seeds 0 1
python -m shelf_env.tools.reach_map --probe eraser milk      # where on each level the arm can reach
python -m shelf_env.tools.make_assets                        # regenerate the custom objects (committed)
python -m shelf_env.tools.measure_objects                    # re-measure sizes (after catalog changes)
```

```python
from shelf_env.env import make_env
from shelf_env.params import ShelfParams

env = make_env(seed=0, params=ShelfParams.preset("hard"))
obs = env.observe()                  # oracle detections + free shelf surface (see Interface)
env.step([0, 0, 0.5, 0, 0, 0, -1])   # OSC delta pose + suction (-1 off, +1 on), as libero_env
env.reset(seed=1)                    # same seed + params -> same scene
env.ground_truth()                   # scoring / logging only
```

## The scene

- **Shelf** (`shelf.py`): an open-front unit on the table, facing the robot. It has boards, side
  panels and a back panel. Level k's floor is the top of board k; `gaps[k]` is its clear height.
  The XML is generated per geometry and loaded as a LIBERO fixture, so it doesn't move.
- **Themes, one per level** (`config.CATALOG`; the default order from the bottom is):

  | Level | Theme | Objects | Hiders (target goes under) |
  |---|---|---|---|
  | 0 | stationery | binder (standing), black / yellow book, notebook, stapler, tape dispenser | file box, pen stand (upside down) |
  | 1 | kitchen | cereal box*, mugs, ketchup, milk, orange juice, tomato sauce, alphabet soup, cookies, butter, cream cheese | black bowl, ramekin, white bowl (upside down) |
  | 2 | hardware* | drill case, paint can, tape measure, hammer, screwdriver, wrench, pliers | screw bin (open bottom), parts cup (upside down) |

  \* Custom objects built from boxes and cylinders (`tools/make_assets.py`): LIBERO has no
  hardware tools. The cereal box was added because LIBERO's kitchen objects are all narrow, and
  nothing could hide a target *behind* it.
- **Targets:** fork, spoon, pen or eraser (libero_env's custom objects), drawn uniformly from
  `params.targets`.
- **Suction for every object:** the simulated suction (`libero_env.SearchEnv`) attaches whatever
  the fingertip touches. The reachability check below makes sure the tip *can* touch each object.
  The 1 mm paper clip is left out: the hand cannot touch it without touching the board.

## Parameters (`params.py`, `ShelfParams`)

| Group | Field | Default | Effect |
|---|---|---|---|
| Shelf | `themes` | stationery, kitchen, hardware | one level per entry, bottom first |
| | `gaps` | auto | clear height per level. Auto: tallest object of the theme + `headroom` (at least `min_gap`) |
| | `headroom` | 0.10 m | auto gaps |
| | `depth`, `width` | 0.25, 0.80 m | inside size |
| | `front_x` | −0.25 | shelf front (the robot base is at x = −0.66) |
| Objects | `objects_per_level` | (4, 5) | drawn per level |
| | `front_row_bias` | 0.3 | chance an object is pushed into the front half, where it hides more |
| | `min_spacing` | 0.02 m | between footprints |
| Target | `targets` | fork, spoon, pen, eraser | |
| | `p_hide` | under 0.4, behind 0.4, open 0.2 | relative chance of each mode |
| | `level_weights` | uniform | relative chance of each level |
| | `behind_max_visible` | 0.3 | a "behind" target may be seen by at most this fraction of the level's front cameras |
| Checks | `check_reach` | on | every object and the target need a reachable suction pose |
| | `reach_zones` | on | objects are only placed where the arm can reach their height class |

Presets: `ShelfParams.preset("easy" | "medium" | "hard", **overrides)`.

| Preset | Objects / level | Front-row bias | p_hide (under / behind / open) | Behind max visible | Headroom | Depth |
|---|---|---|---|---|---|---|
| easy | 2–3 | 0 | 0.3 / 0.2 / 0.5 | 0.6 | 0.12 | 0.25 |
| medium | 4–5 | 0.3 | 0.4 / 0.4 / 0.2 | 0.3 | 0.10 | 0.25 |
| hard | 5–6 | 0.7 | 0.5 / 0.5 / 0 | 0.1 | 0.08 | 0.28 |

### Controlling where the target spawns

Per seed, the target category is drawn first. Then **(level, mode)** is drawn with probability
proportional to `level_weights[level] × p_hide[mode]`, over the pairs this shelf can produce.
This choice is fixed for the seed; when a layout fails a check, only the object placement is
re-drawn. So the requested probabilities hold exactly over the feasible pairs.

Some pairs are physically impossible. `env.feasibility_report()` lists them, and
`ground_truth()["p_pairs"]` gives the probabilities used. With the defaults:

- the 12.6 cm **pen** fits under nothing but the file box, and no occluder is wide enough to hide it;
- **"behind" the eraser on the kitchen level** never passed the checks either.

Feasibility is measured once per parameter set: up to 25 layouts per (target, level, mode), with
the checks. It is cached in `assets/_generated/`.

Example: always behind something, top level only:
`ShelfParams(p_hide={"under": 0, "behind": 1, "open": 0}, level_weights=(0, 0, 1))`.

## What "hidden" means

- **Under:** the target lies under a hider's open side. Round hiders: within 5 mm of the centre,
  random yaw. Boxes: lengthwise. It is invisible from every front camera (checked: 0%).
- **Behind:** the target lies 1–4 cm behind an occluder that is taller than it and wider than it
  plus margins, within the occluder's sides. It is checked by ray casts against the rendered
  geometry from a 7 × 3 grid of cameras 25 cm in front of the level, spanning its width and
  height. It must be hidden from the camera straight ahead, and seen by at most
  `behind_max_visible` of the grid, i.e. "hard but findable" from oblique views.
- **Open:** anywhere free on the level (it may still be partly hidden by chance).

## Reachability: why the gaps and depth are what they are

`reach.py` tests suction approaches with the Panda:

- **Pitches:** 0° (into the level), 30°, 45°, 60°, 75° and 90° (straight down).
- **Azimuths:** from the robot base, and straight in.
- **Hand roll:** wide side horizontal first, then vertical.
- **Poses:** a stand-off pose 6 cm back must clear everything by 5 mm, and the contact pose may
  not penetrate more than 2 mm.

What it showed (measure with `tools/reach_map.py`):

- **The hand sets the limits.** The Panda hand is 20 cm wide across the fingers and 6.4 cm
  thick, and reaches about 12 cm back from the tip, with the wrist behind that.
  - It has to enter a level **with its wide side horizontal**: rolled the other way, it hits
    the boards.
  - It cannot get within about 10 cm of a side panel, so the outer columns are reachable only
    near the front.
- **Flat objects** (under 9 cm tall, which includes every target) need a steep approach, at least
  60°. A shallow one puts the fingers through the board under the object. A steep approach,
  though, raises the wrist into the board above. So flat objects can only be reached in the
  front part of a level:

  | Object class | Default (gaps 32 / 29 / 23 cm, depth 25 cm) |
  |---|---|
  | flat (probe: eraser) | 65–72% of each level reachable |
  | tall (probe: milk) | 76–98% |

  A 30 cm deep shelf drops flat-object reach to about 46–49% on the upper levels; taller gaps
  alone do not fix it. That is why the default depth is 25 cm.
- **The generator therefore maps reachable zones per level and object class** (once per
  geometry, about 2 minutes, cached), and places objects only in their reachable cells. The full
  check then runs on the final layout:
  - **required:** every object and the target can be reached with only the shelf as an
    obstacle. This is the "gaps allow IK solutions" guarantee.
  - **reported:** `target_direct_reachable`, whether the target can be reached once only its
    cover is moved, with everything else in place.

## Interface (planner-safe parts)

Same as `libero_env` (`step`, `get_wrist_rgbd`, `object_box`, `target_spec`, `held_object`,
...), except:

| Call | Returns |
|---|---|
| `observe()` | `detections` (objects on the shelf and the target, at least 50 px in the wrist image), plus `surface_xyz` / `surface_level`: wrist depth pixels that hit a bare shelf floor (instead of `table_xy`) |
| `get_collision_scene()` | boxes of the objects on the shelf and of the shelf's boards and panels |
| `ground_truth()` | **scoring only:** target, level, theme, mode, cover, objects per level, gaps, the probabilities used, front-visible fraction, direct reachability, layout attempts and rejection reasons |

The arm starts at a shelf home pose: the tool 22 cm in front of the middle level, pointing in,
20° down, with the wrist image upright. LIBERO's own start pose would put the hand inside the
shelf.

## Files

```
params.py        ShelfParams + presets
config.py        catalog (themes, roles, hiders), targets, layout / check / reach constants
shelf.py         parametric shelf XML (ShelfGeometry)
objects.py       registers custom objects and the shelf with LIBERO
layout.py        seeded placement: target choice, levels, under / behind / open
visibility.py    front-camera ray casts
reach.py         Panda IK + collision checks, reachable zones
env.py           ShelfEnv (subclass of libero_env.SearchEnv), make_env
render_demo.py   images for a few seeds
tools/           make_assets.py, measure_objects.py, reach_map.py
assets/          custom objects (committed), object_sizes.json, _generated/ (shelf XML and caches, ignored)
```

## Notes

- **Generation time:** about 7–20 s per scene, after a one-time ~2–3 minutes per parameter set
  (zones + feasibility, cached).
- **Building once per parameter set:** the LIBERO scene holds every catalog object and target.
  Unused ones are parked: invisible, non-colliding, weightless and far away. So resets do not
  rebuild the model.
- **Pitfalls found while building this** (kept here so they are not re-learned):
  - robosuite merges an object's inner body into its main body and drops its offset, so the
    shelf geoms are written relative to the main body;
  - `mj_ray` skips geoms with alpha 0, which is how these assets' collision geoms are drawn;
  - after moving the arm, the OSC controller's cached state and goal must be reset, or it drives
    the arm back.

"""BDDL for the search scene, and the seeded layout of objects on the table.

Why the layout is not done in BDDL: LIBERO's placement gives each object a fixed
rotation from its class (no yaw randomisation; the 44 cm desk caddy cannot be
turned), and BDDL has only On/In, no "under". So the BDDL declares the objects
and drops them anywhere on the table; after LIBERO's reset, sample_layout()
picks every pose from the seed and search_env.py moves the objects there.

Footprints are oriented rectangles in the table plane, measured from each
object's collision geometry after reset, so the layout works for any asset.
"""
from dataclasses import dataclass

import numpy as np

from libero_env import config as C

BDDL_TEMPLATE = """(define (problem LIBERO_Kitchen_Tabletop_Manipulation)
  (:domain robosuite)
  (:language find the hidden {target})
    (:regions
      (drop_region
          (:target kitchen_table)
          (:ranges ((-0.35 -0.45 0.30 0.45)))
      )
    )
  (:fixtures
    kitchen_table - kitchen_table
  )
  (:objects
{objects}
  )
  (:obj_of_interest
    {target_id}
  )
  (:init
{init}
  )
  (:goal
    (And (On {target_id} plate_1))
  )
)
"""


def target_id():
    return f"{C.TARGET}_1"


def target_for(seed):
    """Target category for a seed: rotates through TARGETS, or the fixed one in TARGET_MODE."""
    return C.TARGETS[seed % len(C.TARGETS)] if C.TARGET_MODE == "rotate" else C.TARGET_MODE


def target_fits(t_fp, hider):
    """Does a target with footprint t_fp fit under `hider` (see config.HIDERS)?"""
    kind, space = C.HIDERS[hider]
    long_half, short_half = max(t_fp.half), min(t_fp.half)
    if kind == "round":
        return long_half + C.TARGET_OFFSET <= space
    return long_half <= space[0] and short_half <= space[1]


def _R2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _long_axis(fp):
    """Angle of an object's long side at its reset orientation (0 = along world x)."""
    return 0.0 if fp.half[0] >= fp.half[1] else np.pi / 2


def obstacles():
    """Instance name -> (category, zone), honouring USE_MOKA_POT."""
    return {k: v for k, v in C.OBSTACLES.items() if C.USE_MOKA_POT or v[0] != "moka_pot"}


def write_bddl(path):
    objs = {**{k: v[0] for k, v in obstacles().items()}, target_id(): C.TARGET}
    by_cat = {}                         # LIBERO's parser keys objects by category: one line per category
    for name, cat in objs.items():
        by_cat.setdefault(cat, []).append(name)
    text = BDDL_TEMPLATE.format(
        target=C.TARGET, target_id=target_id(),
        objects="\n".join(f"    {' '.join(names)} - {cat}" for cat, names in by_cat.items()),
        init="\n".join(f"    (On {name} kitchen_table_drop_region)" for name in objs))
    with open(path, "w") as f:
        f.write(text)


# ------------------------------------------------------------------ footprints

@dataclass
class Footprint:
    """Object shape for layout, relative to its body origin, in a world-aligned frame at reset."""
    center: np.ndarray          # (2,) footprint centre minus body xy
    half: np.ndarray            # (2,) half extents along world x, y
    z_low: float                # lowest point minus body z
    z_high: float = 0.0         # highest point minus body z


@dataclass
class Rect:
    center: np.ndarray          # (2,)
    half: np.ndarray            # (2,)
    yaw: float

    def corners(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        R = np.array([[c, -s], [s, c]])
        signs = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]])
        return self.center + (signs * self.half) @ R.T


def place_rect(fp, body_xy, yaw):
    """Footprint of an object whose body is at body_xy, turned by yaw from its reset orientation."""
    c, s = np.cos(yaw), np.sin(yaw)
    return Rect(body_xy + np.array([[c, -s], [s, c]]) @ fp.center, fp.half, yaw)


def _overlap(a, b, gap):
    """Separating-axis test for two rectangles, each grown by gap / 2."""
    for r in (a, b):
        for ang in (r.yaw, r.yaw + np.pi / 2):
            axis = np.array([np.cos(ang), np.sin(ang)])
            pa, pb = a.corners() @ axis, b.corners() @ axis
            if pa.max() + gap <= pb.min() or pb.max() + gap <= pa.min():
                return False
    return True


def _gap(a, b):
    """Required free space between two objects: room for the gripper fingers, unless one is flat."""
    if not {a, b} & set(C.FLAT_OBJECTS):
        return C.GRASP_GAP
    return C.MIN_GAP


def _valid(rect, zone, placed, name):
    cs = rect.corners()
    (x0, x1), (y0, y1) = C.ZONE_X, C.ZONE_Y[zone]
    if cs[:, 0].min() < x0 or cs[:, 0].max() > x1 or cs[:, 1].min() < y0 or cs[:, 1].max() > y1:
        return False
    if np.linalg.norm(rect.center - C.ROBOT_BASE_XY) > C.REACH:
        return False
    return not any(_overlap(rect, r, _gap(name, other)) for other, r in placed)


# ------------------------------------------------------------------ layout

@dataclass
class Layout:
    poses: dict                 # name -> (body_xy (2,), yaw) for every obstacle and the target
    hider: str


def sample_layout(footprints, rng):
    """Seeded poses for all obstacles (inside their zone, in reach, no overlap), then the target under a hider.

    footprints: name -> Footprint for every obstacle and the target.
    """
    obs = {n: v for n, v in obstacles().items() if n not in C.STACK_ON}  # stacked objects are placed after
    order = sorted(obs, key=lambda n: -np.prod(footprints[n].half))      # biggest first
    for _ in range(C.MAX_LAYOUTS):
        poses, rects = {}, []
        for name in order:
            zone = obs[name][1]
            fp = footprints[name]
            for _ in range(C.MAX_TRIES):
                yaw = rng.uniform(-np.pi, np.pi)
                want = np.array([rng.uniform(*C.ZONE_X), rng.uniform(*C.ZONE_Y[zone])])   # footprint centre
                c, s = np.cos(yaw), np.sin(yaw)
                body_xy = want - np.array([[c, -s], [s, c]]) @ fp.center
                rect = place_rect(fp, body_xy, yaw)
                if _valid(rect, zone, rects, name):
                    poses[name] = (body_xy, yaw)
                    rects.append((name, rect))
                    break
            else:
                break                                                        # this object did not fit: new layout
        else:
            for top, base in C.STACK_ON.items():                     # on top of its base, centred, slightly turned
                b_xy, b_yaw = poses[base]
                centre = place_rect(footprints[base], b_xy, b_yaw).center
                t = b_yaw + rng.uniform(-0.3, 0.3)
                poses[top] = (centre - _R2(t) @ footprints[top].center, t)
            t_fp = footprints[target_id()]
            hiders = [h for h in C.HIDERS if h in poses and target_fits(t_fp, h)]
            hider = hiders[rng.integers(len(hiders))]
            body_xy, yaw = poses[hider]
            centre = place_rect(footprints[hider], body_xy, yaw).center
            kind, _ = C.HIDERS[hider]
            if kind == "round":
                r, a = C.TARGET_OFFSET * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
                t_yaw = rng.uniform(-np.pi, np.pi)
            else:                                                    # lengthwise along the box's long side
                r, a = 0.0, 0.0
                t_yaw = yaw + _long_axis(footprints[hider]) - _long_axis(t_fp) + np.pi * rng.integers(2)
            c, s = np.cos(t_yaw), np.sin(t_yaw)
            t_xy = centre + r * np.array([np.cos(a), np.sin(a)]) - np.array([[c, -s], [s, c]]) @ footprints[target_id()].center
            poses[target_id()] = (t_xy, t_yaw)
            return Layout(poses, hider)
    raise RuntimeError(f"no valid layout in {C.MAX_LAYOUTS} tries; loosen ZONE_* / REACH / MIN_GAP in config.py")

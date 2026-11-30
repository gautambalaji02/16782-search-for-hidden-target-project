"""Seeded layout of objects on the shelf levels, and where the target hides. Pure geometry.

Inputs: ShelfParams, the shelf geometry, and every object's measured footprint (after its
upside-down / lying-flat pre-rotation). Output: a ShelfLayout with a world pose for every
placed object, the target's pose, and how it is hidden. The environment then checks the
layout in simulation (visibility of a "behind" target, reachability) and asks for another
draw from the same RNG if a check fails, so a seed still gives one deterministic scene.

Per seed:
  1. target category: uniform over params.targets
  2. (level, mode): drawn with probability ~ level_weights[k] * p_hide[mode] over the feasible
     pairs ("under" needs a hider on that level's theme that the target fits under; "behind"
     needs an occluder taller and wider than the target). Steps 1-2 are drawn once per seed
     (draw_choice); only the placement below is re-drawn when a check fails.
  3. each level: n objects ~ U(objects_per_level) from its theme, taller ones excluded if they
     do not fit the gap; the target level always includes the chosen hider / occluder
  4. placement inside the level (oriented rectangles, min_spacing apart), biggest first;
     with probability front_row_bias an object is pushed into the front half
       under:  target near the hider's centre (round: random yaw; rect: lengthwise)
       behind: occluder in the front part, turned so its wide side faces the robot; the
               target right behind it, its sides at least BEHIND_SIDE_MARGIN inside the occluder's
       open:   target anywhere free on the level
"""
from dataclasses import dataclass, field

import numpy as np

from libero_env.scene import Rect, _overlap, place_rect
from shelf_env import config as C

MIN_HEADROOM = 0.04                     # an object goes on a level only if it is this much lower than the gap


@dataclass
class Placement:
    name: str
    level: int
    xy: np.ndarray                      # body xy, world
    yaw: float                          # rad, about world z, after the pre-rotation


@dataclass
class ShelfLayout:
    target: str                         # instance name, e.g. "eraser_1"
    target_level: int
    mode: str                           # "under" | "behind" | "open"
    cover: str = None                   # hider (under) or occluder (behind) instance name
    placements: dict = field(default_factory=dict)   # name -> Placement (objects + target)
    levels: list = field(default_factory=list)       # per level: object names on it
    p_pairs: dict = field(default_factory=dict)       # (level, mode) -> probability it was drawn with


def instance(cat):
    return f"{cat}_1"


def _target_fits(t_fp, spec):
    kind, space = spec
    long_half, short_half = max(t_fp.half), min(t_fp.half)
    if kind == "round":
        return long_half + C.TARGET_OFFSET <= space
    return long_half <= space[0] and short_half <= space[1]


def _height(fp):
    return fp.z_high - fp.z_low


def _occluder_ok(o_fp, t_fp):
    """Taller and wider (along its wide side) than the target, with margins."""
    wide = 2 * max(o_fp.half)
    need = 2 * min(t_fp.half) + 2 * C.BEHIND_SIDE_MARGIN          # target turned to its narrowest side
    return _height(o_fp) >= _height(t_fp) + 0.02 and wide >= need


class LevelBox:
    """Inside of one level in world coordinates."""

    def __init__(self, params, geom, k):
        self.k = k
        self.x0 = params.front_x + C.FRONT_MARGIN
        self.x1 = params.front_x + geom.depth - C.BACK_MARGIN
        self.y0 = params.center_y - geom.width / 2 + C.SIDE_MARGIN
        self.y1 = params.center_y + geom.width / 2 - C.SIDE_MARGIN
        self.floor = C.TABLE_Z + geom.floor_z(k)
        self.gap = geom.gaps[k]
        self.zones = None

    def inside(self, rect, fp=None):
        """Inside the level; and, with zones and a footprint, in a reachable cell for its height."""
        cs = rect.corners()
        ok = (cs[:, 0].min() >= self.x0 and cs[:, 0].max() <= self.x1
              and cs[:, 1].min() >= self.y0 and cs[:, 1].max() <= self.y1)
        if ok and self.zones is not None and fp is not None:
            ok = self.zones.ok(self.k, rect.center, _height(fp))
        return ok


def _body_for(fp, centre, yaw):
    """Body xy that puts the footprint centre at `centre` with this yaw."""
    c, s = np.cos(yaw), np.sin(yaw)
    return centre - np.array([[c, -s], [s, c]]) @ fp.center


def candidates(params, geom, fps, k):
    """Object categories allowed on level k (its theme, low enough for the gap)."""
    theme = params.themes[k]
    return [cat for cat in C.CATALOG[theme] if _height(fps[instance(cat)]) <= geom.gaps[k] - MIN_HEADROOM]


def feasible_pairs(params, geom, fps, target, allowed=None):
    """{(level, mode): probability} for the (level, mode) pairs this target can use.

    allowed: set of (target, level, mode) that worked in simulation (ShelfEnv.feasibility);
    None = geometric test only."""
    t_fp = fps[target]
    lw = params.level_weights or (1.0,) * params.n_levels
    out = {}
    for k in range(params.n_levels):
        cands = candidates(params, geom, fps, k)
        theme = C.CATALOG[params.themes[k]]
        ok = {"open": True,
              "under": any("hider" in theme[c] and _target_fits(t_fp, theme[c]["hider"]) for c in cands),
              "behind": any(_occluder_ok(fps[instance(c)], t_fp) for c in cands)}
        for mode, w in params.p_hide.items():
            if ok[mode] and w > 0 and lw[k] > 0 and (allowed is None or (target, k, mode) in allowed):
                out[(k, mode)] = lw[k] * w
    total = sum(out.values())
    return {key: w / total for key, w in out.items()}


def draw_choice(params, geom, fps, rng, allowed=None):
    """(target, level, mode, pairs): what to hide and how. Drawn once per seed, so a layout that
    fails a check is re-drawn with the same choice and the requested probabilities hold exactly."""
    target = instance(params.targets[rng.integers(len(params.targets))])
    pairs = feasible_pairs(params, geom, fps, target, allowed)
    if not pairs:
        raise RuntimeError(f"no level/mode can hide {target}: check themes, gaps and p_hide")
    keys = list(pairs)
    k_t, mode = keys[rng.choice(len(keys), p=np.array([pairs[key] for key in keys]))]
    return target, k_t, mode, pairs


def sample_layout(params, geom, fps, rng, zones=None, choice=None):
    """One ShelfLayout, or None if the objects did not fit (the caller draws again).

    choice: draw_choice() result (drawn here if None).
    zones: reach.Zones; if given, every object (and the target) is placed only where the arm
    can reach an object of its height class."""
    target, k_t, mode, pairs = choice or draw_choice(params, geom, fps, rng)
    t_fp = fps[target]
    lay = ShelfLayout(target=target, target_level=k_t, mode=mode, p_pairs=pairs)

    for k in range(params.n_levels):
        box = LevelBox(params, geom, k)
        cands = candidates(params, geom, fps, k)
        theme = C.CATALOG[params.themes[k]]
        n = int(rng.integers(params.objects_per_level[0], params.objects_per_level[1] + 1))
        forced = None
        if k == k_t and mode == "under":
            fit = [c for c in cands if "hider" in theme[c] and _target_fits(t_fp, theme[c]["hider"])]
            forced = fit[rng.integers(len(fit))]
        elif k == k_t and mode == "behind":
            fit = [c for c in cands if _occluder_ok(fps[instance(c)], t_fp)]
            forced = fit[rng.integers(len(fit))]
        rest = [c for c in cands if c != forced]
        chosen = list(rng.choice(rest, size=min(n - (forced is not None), len(rest)), replace=False))
        names = ([instance(forced)] if forced else []) + [instance(c) for c in chosen]
        box.zones = zones
        placed = _place_level(params, box, names, fps, rng, lay if k == k_t else None, forced)
        if placed is None:
            return None
        lay.levels.append(names)
        lay.placements.update(placed)
        if forced:
            lay.cover = instance(forced)
    return lay


def _place_level(params, box, names, fps, rng, lay, forced):
    rects, out = [], {}
    order = list(names)
    if forced:                                                     # the hider / occluder first, then the target
        order.remove(instance(forced))
        order = [instance(forced)] + sorted(order, key=lambda n: -np.prod(fps[n].half))
    else:
        order = sorted(order, key=lambda n: -np.prod(fps[n].half))
    depth = box.x1 - box.x0
    for i, name in enumerate(order):
        fp = fps[name]
        is_cover = forced is not None and i == 0
        for _ in range(C.MAX_TRIES):
            if is_cover and lay.mode == "behind":                  # wide side faces the robot, in the front part
                yaw = (0.0 if fp.half[1] >= fp.half[0] else np.pi / 2) + rng.uniform(-0.15, 0.15)
                x = rng.uniform(box.x0, box.x0 + 0.5 * depth)
            else:
                yaw = rng.uniform(-np.pi, np.pi)
                front = rng.random() < params.front_row_bias
                x = rng.uniform(box.x0, box.x0 + (0.5 if front else 1.0) * depth)
            centre = np.array([x, rng.uniform(box.y0, box.y1)])
            xy = _body_for(fp, centre, yaw)
            rect = place_rect(fp, xy, yaw)
            if box.inside(rect, fp) and not any(_overlap(rect, r, params.min_spacing) for r in rects):
                out[name] = (xy, yaw, rect)
                rects.append(rect)
                break
        else:
            return None
        if is_cover:                                               # place the target right after its cover
            t = _place_target(params, box, fps, lay, name, out[name], rects, rng)
            if t is None:
                return None
            out[lay.target] = t
            rects.append(t[2])
    if lay is not None and lay.mode == "open":
        t = _place_open_target(params, box, fps, lay, rects, rng)
        if t is None:
            return None
        out[lay.target] = t
    return {n: Placement(n, box.k, xy, yaw) for n, (xy, yaw, _) in out.items()}


def _place_target(params, box, fps, lay, cover, cover_pose, rects, rng):
    t_fp = fps[lay.target]
    c_xy, c_yaw, c_rect = cover_pose
    if lay.mode == "under":
        spec = C.CATALOG[params.themes[box.k]][cover.rsplit("_", 1)[0]]["hider"]
        if spec[0] == "round":
            r, a = C.TARGET_OFFSET * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            centre, yaw = c_rect.center + r * np.array([np.cos(a), np.sin(a)]), rng.uniform(-np.pi, np.pi)
        else:                                                      # lengthwise along the box's long side
            long_cover = 0.0 if fps[cover].half[0] >= fps[cover].half[1] else np.pi / 2
            long_t = 0.0 if t_fp.half[0] >= t_fp.half[1] else np.pi / 2
            centre, yaw = c_rect.center, c_yaw + long_cover - long_t + np.pi * rng.integers(2)
        xy = _body_for(t_fp, centre, yaw)
        return xy, yaw, place_rect(t_fp, xy, yaw)
    # behind: just past the occluder's back face, within its sides
    o_half = fps[cover].half
    wide_along_y = o_half[1] >= o_half[0]
    o_w = (o_half[1] if wide_along_y else o_half[0])               # occluder half-width across the shelf
    o_d = (o_half[0] if wide_along_y else o_half[1])               # occluder half-depth
    t_long, t_short = max(t_fp.half), min(t_fp.half)
    across = t_long if t_long <= o_w - C.BEHIND_SIDE_MARGIN else t_short   # target's half-extent across
    along_y = across == t_long                                     # long side across the shelf?
    t_yaw = c_yaw + (0.0 if (t_fp.half[1] >= t_fp.half[0]) == along_y else np.pi / 2) + np.pi * rng.integers(2)
    for _ in range(C.MAX_TRIES):
        depth_half = t_short if along_y else t_long
        dx = o_d + rng.uniform(*C.BEHIND_GAP) + depth_half
        dy = rng.uniform(-(o_w - across - C.BEHIND_SIDE_MARGIN), o_w - across - C.BEHIND_SIDE_MARGIN)
        centre = c_rect.center + np.array([dx, dy])                # +x = deeper into the shelf
        xy = _body_for(t_fp, centre, t_yaw)
        rect = place_rect(t_fp, xy, t_yaw)
        if box.inside(rect, t_fp) and not any(_overlap(rect, r, 0.005) for r in rects):
            return xy, t_yaw, rect
    return None


def _place_open_target(params, box, fps, lay, rects, rng):
    t_fp = fps[lay.target]
    for _ in range(C.MAX_TRIES):
        yaw = rng.uniform(-np.pi, np.pi)
        centre = np.array([rng.uniform(box.x0, box.x1), rng.uniform(box.y0, box.y1)])
        xy = _body_for(t_fp, centre, yaw)
        rect = place_rect(t_fp, xy, yaw)
        if box.inside(rect, t_fp) and not any(_overlap(rect, r, params.min_spacing) for r in rects):
            return xy, yaw, rect
    return None

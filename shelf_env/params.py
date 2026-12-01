"""ShelfParams: every knob of the shelf scene. A scene is fully described by (seed, ShelfParams).

Difficulty grows with: more objects per level, more of them pushed to the front row (they hide
what is behind), "behind"/"under" targets instead of "open", a lower behind_max_visible (fewer
views see a target that is behind something), deeper shelves, smaller headroom (tighter gaps),
more levels.

Where the target spawns is controlled by two independent distributions:
  level_weights  relative chance of each level (bottom first)
  p_hide         relative chance of "under" (a hider), "behind" (an occluder), "open"
The (level, mode) pair is drawn with probability proportional to level_weights[k] * p_hide[mode]
among the pairs that are possible for the scene (e.g. "under" needs a hider on that level that
the target fits under). Impossible pairs are dropped and the rest renormalised, so the requested
probabilities hold exactly whenever every pair is possible; ShelfLayout records what was drawn.

  ShelfParams()                         # the "medium" preset
  ShelfParams.preset("hard")
  ShelfParams(p_hide={"under": 0, "behind": 1, "open": 0}, level_weights=(0, 0, 1))   # behind, top level only
"""
from dataclasses import asdict, dataclass, field, replace

from shelf_env import config as C


@dataclass
class ShelfParams:
    # --- shelf geometry
    themes: tuple = ("stationery", "kitchen", "hardware")   # one per level, bottom to top
    gaps: tuple = None                  # clear height per level (m); None = auto: tallest object on the level + headroom
    headroom: float = 0.10              # auto gaps: free space above the tallest object (room for the suction tool)
    min_gap: float = 0.16               # auto gaps never go below this
    depth: float = 0.25                 # inside depth of the shelf
    width: float = 0.80                 # inside width
    board: float = 0.018
    plinth: float = 0.02
    front_x: float = -0.25              # x of the shelf's open front (the robot base is at x = -0.66)
    center_y: float = 0.0
    # --- objects
    objects_per_level: tuple = (4, 5)   # (min, max) objects per level, drawn per level
    front_row_bias: float = 0.3         # chance an object is pushed into the front half of the depth
    min_spacing: float = 0.02           # free space between object footprints
    # --- target
    targets: tuple = C.TARGETS          # categories the target is drawn from (uniformly)
    p_hide: dict = field(default_factory=lambda: {"under": 0.4, "behind": 0.4, "open": 0.2})
    level_weights: tuple = None         # relative chance per level; None = uniform
    behind_max_visible: float = 0.3     # "behind": max fraction of the level's front cameras that see the target
    # --- validation
    check_reach: bool = True            # every object and the target must have a reachable suction pose (reach.py)
    cover_pickable: bool = True         # the hider / occluder must be pickable with every other object in place
    reach_zones: bool = True            # place objects only where the arm can reach them (reach.zone_maps, cached)

    @property
    def n_levels(self):
        return len(self.themes)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        for k in ("themes", "gaps", "objects_per_level", "targets", "level_weights"):
            if d.get(k) is not None:
                d[k] = tuple(d[k])
        return cls(**d)

    @classmethod
    def preset(cls, name, **overrides):
        """'easy' | 'medium' | 'hard', with any field overridden."""
        p = {
            "easy": dict(objects_per_level=(2, 3), front_row_bias=0.0,
                         p_hide={"under": 0.3, "behind": 0.2, "open": 0.5}, behind_max_visible=0.6, headroom=0.12),
            "medium": dict(),
            "hard": dict(objects_per_level=(5, 6), front_row_bias=0.7, depth=0.28,
                         p_hide={"under": 0.5, "behind": 0.5, "open": 0.0}, behind_max_visible=0.1, headroom=0.08),
        }[name]
        return replace(cls(), **{**p, **overrides})

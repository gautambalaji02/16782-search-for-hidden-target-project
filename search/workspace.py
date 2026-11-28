"""Workspace presets: where the target can be, where covers are parked, how big the table is.

A workspace is carried by SceneInfo, so every module that needs the search region
(scene generation, coverage grid, view sampling, task planner, map) reads it from
the scene instead of from global constants. That lets one process run scenes with
different workspaces (the evaluation pipeline does).

The search region is a bounding box (the coverage grid's extent), optionally cut
down to an annular sector around the robot base:
    r_range[0] <= |xy| <= r_range[1]   and   |atan2(y, x)| <= max_angle
Cells of the grid outside the region are never searched (coverage.OUTSIDE).

Presets
  standard  the original 0.35 x 0.60 m rectangle in front of the robot (0.21 m^2),
            parking strips at y = +-0.35. Identical to the behaviour before presets.
  wide      sector r in [0.30, 0.68] m, |angle| <= 75 deg (0.49 m^2, ~2.3x standard),
            covering the front and both sides of the base. Parking spots lie beyond
            the sector edges (95-120 deg, beside and slightly behind the base), so a
            parked cover never hides a cell. The table is enlarged to hold them.
            Reachability was checked: camera views by IK succeed over the whole sector
            and top-down grasps succeed at every parking spot.
"""
from dataclasses import dataclass, field

import numpy as np

from search import config as C


@dataclass(frozen=True)
class Workspace:
    name: str
    region_x: tuple                     # bounding box of the search region (coverage grid extent)
    region_y: tuple
    park_spots: tuple                   # (x, y) cover parking spots, outside the region
    ee_bounds: dict                     # g_pinch / camera must stay inside (planner validity)
    cover_max_reach: float = C.COVER_MAX_REACH
    r_range: tuple = None               # (r_min, r_max) from the base, or None (rectangle only)
    max_angle: float = None             # rad, |atan2(y, x)| limit, or None
    table_half: tuple = None            # (hx, hy) of the table top, None = keep the base scene's table
    table_center_x: float = 0.45
    view_frame: str = "world"           # "world": view offsets in world x/y; "radial": rotated by the
                                        # azimuth of the looked-at point (camera stays on the base side)
    map_px_per_m: int = C.MAP_PX_PER_M
    extra: dict = field(default_factory=dict)

    # ------------------------------------------------------------ geometry

    @property
    def area(self):
        """m^2 of the search region (Monte Carlo for sectors; exact enough for reporting)."""
        g = np.stack(np.meshgrid(np.linspace(*self.region_x, 400), np.linspace(*self.region_y, 400),
                                 indexing="ij"), -1)
        box = (self.region_x[1] - self.region_x[0]) * (self.region_y[1] - self.region_y[0])
        return float(box * self.contains(g).mean())

    def contains(self, xy, margin=0.0):
        """Bool per point (..., 2): inside the region with `margin` to spare on every side."""
        xy = np.asarray(xy, float)
        x, y = xy[..., 0], xy[..., 1]
        ok = ((x >= self.region_x[0] + margin) & (x <= self.region_x[1] - margin)
              & (y >= self.region_y[0] + margin) & (y <= self.region_y[1] - margin))
        if self.r_range is not None:
            r = np.hypot(x, y)
            ok &= (r >= self.r_range[0] + margin) & (r <= self.r_range[1] - margin)
        if self.max_angle is not None:
            # Distance to each boundary ray through the base, measured along its inward normal
            # (valid for a convex sector, max_angle <= 90 deg).
            s, c = np.sin(self.max_angle), np.cos(self.max_angle)
            ok &= (x * s - y * c >= margin) & (x * s + y * c >= margin)
        return ok

    def sample(self, rng, margin=0.0):
        """Uniform random point inside the region (rejection sampling in the bounding box)."""
        for _ in range(10000):
            p = np.array([rng.uniform(*self.region_x), rng.uniform(*self.region_y)])
            if self.contains(p, margin):
                return p
        raise RuntimeError(f"workspace {self.name}: no point with margin {margin}")

    def outline(self, n=64):
        """Closed polyline (N, 2) of the region boundary, for drawing."""
        if self.r_range is None:
            (x0, x1), (y0, y1) = self.region_x, self.region_y
            return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        a = np.linspace(-self.max_angle, self.max_angle, n)
        outer = self.r_range[1] * np.stack([np.cos(a), np.sin(a)], -1)
        inner = self.r_range[0] * np.stack([np.cos(a[::-1]), np.sin(a[::-1])], -1)
        return np.vstack([outer, inner])

    def drawing_extent(self, margin):
        """(xmin, xmax, ymin, ymax) covering the region, the parking spots and a margin."""
        pts = np.vstack([self.outline(), np.array(self.park_spots)])
        lo, hi = pts.min(0) - margin, pts.max(0) + margin
        return lo[0], hi[0], lo[1], hi[1]


def _sector_spots(angles_deg, radii):
    return tuple((round(r * np.cos(np.deg2rad(a)), 3), round(sgn * r * np.sin(np.deg2rad(a)), 3))
                 for sgn in (1, -1) for a, r in zip(angles_deg, radii))


STANDARD = Workspace(
    name="standard",
    region_x=C.SEARCH_REGION["x"], region_y=C.SEARCH_REGION["y"],
    park_spots=tuple(C.PARK_SPOTS), ee_bounds=dict(C.EE_BOUNDS),
)

_WIDE_ANGLE = np.deg2rad(75.0)
_WIDE_R = (0.30, 0.68)
WIDE = Workspace(
    name="wide",
    region_x=(round(_WIDE_R[0] * np.cos(_WIDE_ANGLE), 3), _WIDE_R[1]),
    region_y=(-round(_WIDE_R[1] * np.sin(_WIDE_ANGLE), 3), round(_WIDE_R[1] * np.sin(_WIDE_ANGLE), 3)),
    r_range=_WIDE_R, max_angle=float(_WIDE_ANGLE),
    # Three spots per side, >= PARK_CLEARANCE apart, footprints clear of the sector edge.
    park_spots=_sector_spots([95, 95, 115], [0.38, 0.52, 0.45]),
    ee_bounds={"x": (-0.25, 0.78), "y": (-0.75, 0.75), "z": C.EE_BOUNDS["z"]},
    table_half=(0.65, 0.80), table_center_x=0.40,
    view_frame="radial",
    map_px_per_m=560,
)

WORKSPACES = {w.name: w for w in (STANDARD, WIDE)}


def get(name_or_ws):
    if isinstance(name_or_ws, Workspace):
        return name_or_ws
    try:
        return WORKSPACES[name_or_ws]
    except KeyError:
        raise ValueError(f"unknown workspace {name_or_ws!r}; choose from {sorted(WORKSPACES)}") from None

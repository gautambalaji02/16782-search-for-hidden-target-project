"""Belief on the shelf: one 2D cell grid per shelf level, stacked into a single array.

Level k's grid covers the inside of that level (front_x .. front_x + depth, the shelf's width)
at its floor height. The grids are stacked along the first axis, bottom level first, with SEP
rows between them that are marked explored forever: the target footprint (erosion / dilation in
greedy_search.belief) can never straddle two levels, so all of SearchMap's viable-cell logic
works unchanged on the stacked array.

Per cell the map also keeps its floor height (`z`) and level (`level`, -1 in a separator row).
"""
import numpy as np

from greedy_search.belief import CELL, CELL_Z, SearchMap, ViewModel, _target_kernels
from shelf_env import config as SC

SEP = 2                                 # explored rows between two levels' grids


class ShelfMap(SearchMap):
    def __init__(self, target, env):
        self.target = target
        g, p = env.geom, env.params
        self.x0 = p.front_x
        self.y0 = p.center_y - g.width / 2
        self.rows = int(round(g.depth / CELL))                       # rows (x) per level
        self.ny = int(round(g.width / CELL))
        self.n_levels = g.n_levels
        self.floors = np.array([SC.TABLE_Z + g.floor_z(k) for k in range(g.n_levels)])
        self.offset = [k * (self.rows + SEP) for k in range(g.n_levels)]   # first row of each level
        self.nx = self.offset[-1] + self.rows
        xc = self.x0 + (np.arange(self.rows) + 0.5) * CELL
        yc = self.y0 + (np.arange(self.ny) + 0.5) * CELL
        self.centers = np.zeros((self.nx, self.ny, 2))
        self.z = np.zeros((self.nx, self.ny))
        self.level = np.full((self.nx, self.ny), -1)
        for k, o in enumerate(self.offset):
            self.centers[o:o + self.rows] = np.stack(np.meshgrid(xc, yc, indexing="ij"), -1)
            self.z[o:o + self.rows] = self.floors[k]
            self.level[o:o + self.rows] = k
        self.valid = self.level >= 0
        self.explored = ~self.valid                                  # separator rows: never searched
        self.objects = {}
        self.kernels = _target_kernels(target["length"], target["width"])

    def update(self, obs):
        """Explored cells from bare-floor points (surface_xyz / surface_level), and every detected object."""
        P, lv = obs["surface_xyz"], obs["surface_level"]
        i = np.floor((P[:, 0] - self.x0) / CELL).astype(int)
        j = np.floor((P[:, 1] - self.y0) / CELL).astype(int)
        ok = (i >= 0) & (i < self.rows) & (j >= 0) & (j < self.ny)
        rows = np.asarray(self.offset)[lv[ok]] + i[ok]
        before = self.explored.sum()
        self.explored[rows, j[ok]] = True
        found = None
        for det in obs["detections"]:
            if det["category"] == self.target["category"]:
                found = det
                continue
            entry = self.objects.setdefault(det["id"], {"category": det["category"], "moved": False})
            entry["box"] = det["box"]
            entry.setdefault("box0", det["box"])
        return int(self.explored.sum() - before), found

    def level_of(self, box):
        """The level an object stands on (its bottom is nearest that floor)."""
        return int(np.argmin(np.abs(self.floors - box["z"][0])))

    def footprint(self, box, pad=0.0):
        return super().footprint(box, pad) & (self.level == self.level_of(box))

    def cell_xyz(self, mask):
        return np.c_[self.centers[mask], self.z[mask]]

    def row_of(self, x, level):
        """Map row of a world x on a level (for drawing)."""
        return self.offset[level] + int(np.clip((x - self.x0) / CELL, 0, self.rows - 1))


class ShelfViewModel(ViewModel):
    """ViewModel on the stacked grid: cell points at their own floor height, and the shelf's boards and
    panels (known furniture) block the view as well as the seen objects."""

    def __init__(self, smap, K, image_hw, boards):
        self.smap, self.K, (self.h, self.w) = smap, K, image_hw
        self.max_range = None                                        # the shelf sensor has no range limit
        self.points = np.c_[smap.centers.reshape(-1, 2), (smap.z + CELL_Z).reshape(-1)]
        self.boards = list(boards)

    def visible(self, T_world_cam, boxes):
        return super().visible(T_world_cam, list(boxes) + self.boards) & self.smap.valid

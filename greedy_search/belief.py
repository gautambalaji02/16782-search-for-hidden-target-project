"""The planner's belief: a 2D map of explored cells, the objects seen so far, and where the target could still fit.

Map: CELL m squares over the search area. A cell is EXPLORED once a wrist depth pixel
showed bare table in it; everything else is unexplored (including cells under objects:
the planner has no idea what is under anything until it lifts it).

Target size: the target (e.g. an 8.6 x 1.1 cm fork) can only be somewhere it fits. For
each of N_YAWS rotations, the target's footprint is a small kernel; a centre is possible if
the whole footprint lies on unexplored cells (erosion), and the cells such a placement
covers are viable (dilation of the possible centres). VIABLE = union over rotations.
Unexplored pockets too small for the target are therefore not worth looking at.

View prediction: which cells a camera pose would see, using only the SEEN objects as
occluders (each an oriented box from the table up). Objects not seen yet are invisible to
this model, so early predictions can be optimistic; the map is always updated from what
the camera really saw.
"""
import cv2
import numpy as np

CELL = 0.01                         # m
AREA_X = (-0.35, 0.15)              # search area in the world frame (both zones and the midline)
AREA_Y = (-0.40, 0.40)
TABLE_Z = 0.90
N_YAWS = 8                          # target rotations tried (0 .. 180 deg)
CELL_Z = 0.003                      # m, cell sample points just above the table


class SearchMap:
    def __init__(self, target):
        """target: env.target_spec() -> {"category", "length", "width", ...}."""
        self.target = target
        self.nx = int(round((AREA_X[1] - AREA_X[0]) / CELL))
        self.ny = int(round((AREA_Y[1] - AREA_Y[0]) / CELL))
        xc = AREA_X[0] + (np.arange(self.nx) + 0.5) * CELL
        yc = AREA_Y[0] + (np.arange(self.ny) + 0.5) * CELL
        self.centers = np.stack(np.meshgrid(xc, yc, indexing="ij"), -1)        # (nx, ny, 2)
        self.explored = np.zeros((self.nx, self.ny), bool)
        self.objects = {}           # id -> {"category", "box", "moved"}
        self.kernels = _target_kernels(target["length"], target["width"])

    # ------------------------------------------------------------ updates

    def update(self, obs):
        """Add an observation: explored cells from table points, and every detected object."""
        ij = np.floor((obs["table_xy"] - [AREA_X[0], AREA_Y[0]]) / CELL).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.nx) & (ij[:, 1] >= 0) & (ij[:, 1] < self.ny)
        before = self.explored.sum()
        self.explored[ij[ok, 0], ij[ok, 1]] = True
        found = None
        for det in obs["detections"]:
            if det["category"] == self.target["category"]:
                found = det
                continue
            entry = self.objects.setdefault(det["id"], {"category": det["category"], "moved": False})
            entry["box"] = det["box"]
            entry.setdefault("box0", det["box"])              # where it stood when first seen
        return int(self.explored.sum() - before), found

    # ------------------------------------------------------------ queries

    def viable(self, explored=None):
        """Bool grid: cells some placement of the target could cover, given `explored` (default: current)."""
        free = (~(self.explored if explored is None else explored)).astype(np.uint8)
        out = np.zeros_like(free)
        for k in self.kernels:
            centres = cv2.erode(free, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            out |= cv2.dilate(centres, k)
        return out.astype(bool)

    def footprint(self, box, pad=0.0):
        """Bool grid: cells whose centre lies inside an object's box (grown by pad)."""
        c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
        d = self.centers - box["center"]
        lx, ly = d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c
        return (np.abs(lx) <= box["half"][0] + pad) & (np.abs(ly) <= box["half"][1] + pad)

    def cell_xy(self, mask):
        return self.centers[mask]


def _target_kernels(length, width):
    """Binary footprint kernels of the target at N_YAWS rotations (odd size, centred)."""
    r = int(np.ceil(length / 2 / CELL))
    off = np.arange(-r, r + 1) * CELL
    X, Y = np.meshgrid(off, off, indexing="ij")
    ks = []
    for a in np.linspace(0, np.pi, N_YAWS, endpoint=False):
        u = X * np.cos(a) + Y * np.sin(a)
        v = -X * np.sin(a) + Y * np.cos(a)
        k = (np.abs(u) <= length / 2) & (np.abs(v) <= max(width / 2, CELL / 2))
        ks.append(k.astype(np.uint8))
    return ks


class ViewModel:
    """Predicts which cells a wrist-camera pose sees, with the seen objects as box occluders."""

    def __init__(self, smap, K, image_hw, max_range=None):
        """max_range: the sensor only certifies cells within this distance (m) of the camera (None: any)."""
        self.smap, self.K, (self.h, self.w) = smap, K, image_hw
        self.max_range = max_range
        c = smap.centers.reshape(-1, 2)
        self.points = np.c_[c, np.full(len(c), TABLE_Z + CELL_Z)]

    def visible(self, T_world_cam, boxes):
        """Bool grid of cells in view and not blocked by any of `boxes` (object_box dicts)."""
        R, o = T_world_cam[:3, :3], T_world_cam[:3, 3]
        pc = (self.points - o) @ R                                   # camera frame: x right, y down, z forward
        z = pc[:, 2]
        uv = (pc @ self.K.T)[:, :2] / np.maximum(z, 1e-6)[:, None]
        vis = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < self.w) & (uv[:, 1] >= 0) & (uv[:, 1] < self.h)
        if self.max_range is not None:
            vis &= np.linalg.norm(pc, axis=1) <= self.max_range
        idx = np.flatnonzero(vis)
        if len(idx) and boxes:
            vis[idx] = ~_occluded(o, self.points[idx], boxes)
        return vis.reshape(self.smap.nx, self.smap.ny)


def _occluded(o, P, boxes):
    """(K,) True where the segment o -> P[k] passes through any box (slab test in each box frame)."""
    hit = np.zeros(len(P), bool)
    for b in boxes:
        c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
        R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])                 # world -> box frame
        ctr = np.r_[b["center"], (b["z"][0] + b["z"][1]) / 2]
        h = np.r_[b["half"], (b["z"][1] - b["z"][0]) / 2]
        ob = R @ (o - ctr)
        d = (P - ctr) @ R.T - ob
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-h - ob) / d, (h - ob) / d
        inside = np.abs(ob) <= h
        lo = np.where(d == 0, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2))
        hi = np.where(d == 0, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2))
        t_in, t_out = lo.max(1), hi.min(1)
        hit |= (t_in <= t_out) & (t_out > 0) & (t_in < 1 - 1e-6)
    return hit

"""Greedy and weighted search planners on the shelf (shelf_env): looks and lifts.

ShelfGreedy / ShelfWeighted are greedy_search.GreedyPlanner / assoc_search.WeightedPlanner with the
shelf's map (one grid per level, map.py), view model (boards block the view) and motion (back out in
front of the shelf between levels, motion.py). The decision rule is unchanged:
score = (value of the viable cells a view rules out) / time.

Views: aimed at a random viable cell, from in front of it (within VIEW_AZ of "toward the robot"),
VIEW_ELEV above the level's floor and VIEW_DIST away, so the camera looks into the level under the
board above.
"""
import cv2
import numpy as np

from assoc_search.planner import WeightedPlanner, _edge_distance, _is_behind, infer_relation, region
from greedy_search.motion import look_at_R
from greedy_search.planner import CAM_SPEED, LIFT_FIXED_T, PLAN_BGR, ROBOT_BASE, VIEW_FIXED_T, GreedyPlanner
from shelf_search.map import ShelfMap, ShelfViewModel
from shelf_search.motion import ShelfMotion

VIEW_DIST = (0.15, 0.40)        # m, camera to the looked-at cell
VIEW_ELEV = (5, 60)             # deg above the level's floor (steep ones look in from outside, over the front edge)
IK_KEEP = 4                     # views that pass the IK check, best first (IK is the slow part)
IK_TRIES = 20
VIEW_AZ = 80                    # deg either side of "toward the robot" (hidden spots often need a view from the side)
SHELF_N_VIEWS = 80              # view samples per decision (few poses near the shelf are both clear and reachable)
REACH = 0.85                    # m, camera at most this far from the robot base (horizontally)
BEHIND_BAND = 0.08              # m behind a lifted object that its lift opens up for views
PARK_TRAVEL = 0.8               # m, shelf to a parking spot beside it (time estimate)
PEEK_T = 4.0                    # s, the look after a lift (time estimate)
PEEK_VIEWS = [(0, 35, 0.25), (25, 35, 0.25), (-25, 35, 0.25), (0, 20, 0.30), (40, 25, 0.28), (-40, 25, 0.28), (0, 50, 0.22)]   # (az, elev deg, m)
SET_ASIDE_N = 6                 # candidate spots on the object's own level when the table is full
SET_ASIDE_PAD = 0.02            # m clear of the other objects there
SET_ASIDE_STRIDE = 3            # every 3rd candidate cell (nearest first)
SURVEY = [(0.22, 0.06), (0.26, 0.10), (0.18, 0.04)]   # (m toward the robot, m up) for the look around a find


class ShelfMixin:
    # ------------------------------------------------------------ scene hooks

    def _make_map(self):
        return ShelfMap(self.env.target_spec(), self.env)

    def _make_view_model(self, obs):
        return ShelfViewModel(self.map, obs["K"], obs["rgb"].shape[:2], self.env.shelf_boxes().values())

    def _make_motion(self):
        """ShelfMotion moves the arm to a comfortable start pose in front of the shelf (see motion.py):
        observe again from there."""
        motion = ShelfMotion(self.env, self._on_step)
        motion.shelf_spots = self._shelf_spots
        self._absorb(self.env.observe())
        return motion

    # ------------------------------------------------------------ options

    def _view_options(self, viable, n_viable):
        cells = self.map.cell_xyz(viable)
        cam_now = self.env.wrist_pose()[:3, 3]
        boxes = self._boxes()
        m = self.motion
        out = []
        for _ in range(SHELF_N_VIEWS):
            look = cells[self.rng.integers(len(cells))]
            toward = (ROBOT_BASE - look[:2]) / np.linalg.norm(ROBOT_BASE - look[:2])
            a = np.deg2rad(self.rng.uniform(-VIEW_AZ, VIEW_AZ))
            h = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ toward
            e, r = np.deg2rad(self.rng.uniform(*VIEW_ELEV)), self.rng.uniform(*VIEW_DIST)
            cam = look + r * np.r_[np.cos(e) * h, np.sin(e)]
            if np.linalg.norm(cam[:2] - ROBOT_BASE) > REACH or not m.view_ok(cam, look):
                continue
            R = look_at_R(cam, look, m.look_ref)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, cam
            seen = self.vm.visible(T, boxes)
            if self.retry:
                seen &= ~self.stale
            gain = n_viable - self._value(self.map.viable(self.map.explored | seen))
            if m._segment_clear(cam_now, cam, R):
                d = np.linalg.norm(cam - cam_now)
            else:                                                     # out, across, in
                d = (cam_now[0] - m.x_out) + np.linalg.norm(cam[1:] - cam_now[1:]) + (cam[0] - m.x_out)
            t = d / CAM_SPEED + VIEW_FIXED_T
            out.append({"kind": "view", "gain": gain, "time": t, "score": gain / t, "cam": cam, "look": look, "seen": seen})
        keep = []                                                     # best first, until IK_KEEP are reachable
        for o in sorted(out, key=lambda o: -o["score"])[:IK_TRIES]:
            if m.view_reachable(o["cam"], o["look"]):
                keep.append(o)
                if len(keep) >= IK_KEEP:
                    break
        return keep

    def _lift_options(self, n_viable):
        """Lift a seen object off the shelf: it reveals the cells under it and, for the views after it, the
        band behind it (BEHIND_BAND). Time: there, the pick, out to a parking spot beside the shelf, a peek."""
        eef = self.env.eef_pos()
        out = []
        for name, o in self.map.objects.items():
            if o["moved"] or name in self.motion.unreachable:
                continue
            if self.motion.park_choice(None, o["box"], name) is None and not self._shelf_spots(name, o["box"], 1):
                continue
            box = o["box"]
            k = self.map.level_of(box)
            same = self.map.level == k
            d = _edge_distance(self.map.centers, box)
            behind = same & (d > 0) & (d <= BEHIND_BAND) & _is_behind(self.map.centers, box)
            gain = n_viable - self._value(self.map.viable(self.map.explored | self.map.footprint(box) | behind))
            far = np.linalg.norm(np.r_[box["center"], box["z"][1]] - eef) + PARK_TRAVEL
            t = far / CAM_SPEED + LIFT_FIXED_T + PEEK_T
            out.append({"kind": "lift", "gain": gain, "time": t, "score": gain / t, "object": name,
                        "reveal": self.map.footprint(box) | behind})
        return out

    def _return_parked(self):
        """The table planner frees a parking spot by returning a parked object; on the shelf a lifted object
        is set aside on its own level instead (_shelf_spots), so nothing is returned."""
        return None

    def _shelf_spots(self, name, box, n=SET_ASIDE_N):
        """Offsets (dx, dy) that move `box` to searched floor on its own level, clear of the other objects
        (SET_ASIDE_PAD), nearest first: where a lifted object goes when no table spot is left."""
        k = self.map.level_of(box)
        here = self.map.footprint(box)
        if not here.any():
            return []
        others = np.zeros_like(here)
        for m, o in self.map.objects.items():
            if m != name:
                others |= self.map.footprint(o["box"], SET_ASIDE_PAD)
        c0 = np.asarray(box["center"], float)
        cand = self.map.centers[(self.map.level == k) & self.map.explored]
        cand = cand[np.argsort(np.linalg.norm(cand - c0, axis=1))][::SET_ASIDE_STRIDE]
        out = []
        for c in cand:
            fp = self.map.footprint({**box, "center": c})
            if fp.sum() >= here.sum() and not (fp & (~self.map.explored | others | here)).any():
                out.append(tuple(np.round(c - c0, 3)))
                if len(out) >= n:
                    break
        return out

    def _peek(self, box):
        """Look into the spot a lifted object left (under it and behind it), from in front of it."""
        k = self.map.level_of(box)
        g = np.r_[box["center"], self.map.floors[k]]
        toward = (ROBOT_BASE - g[:2]) / np.linalg.norm(ROBOT_BASE - g[:2])
        m = self.motion
        for az, el, r in PEEK_VIEWS:
            a = np.deg2rad(az)
            h = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ toward
            cam = g + r * np.r_[np.cos(np.deg2rad(el)) * h, np.sin(np.deg2rad(el))]
            if m.view_ok(cam, g) and m.view_reachable(cam, g):
                self.status = "peek at the uncovered spot"
                self.plan = {"cam": cam, "look": g, "text": f"next: look at the uncovered spot ({g[0]:+.2f}, {g[1]:+.2f})"}
                return m.go_view(cam, g)
        return False

    # ------------------------------------------------------------ ending

    def _finish(self):
        """One look at the found target from in front of it (so its neighbours are seen and can be credited),
        then the usual ending. After detection: does not change the time to find."""
        t = np.r_[self.found["box"]["center"], self.map.floors[self.map.level_of(self.found["box"])]]
        toward = (ROBOT_BASE - t[:2]) / np.linalg.norm(ROBOT_BASE - t[:2])
        m = self.motion
        m.stopped, m.interruptible = False, False
        for back, up in SURVEY:
            cam = t + np.r_[back * toward, up]
            if m.held is None and m.view_ok(cam, t) and m.view_reachable(cam, t):
                self.status = f"FOUND {self.found['id']}: looking around it"
                m.go_view(cam, t)
                break
        GreedyPlanner._finish(self)

    # ------------------------------------------------------------ video

    def _map_image(self, size):
        """The levels' grids stacked, top level at the top, robot side at the bottom of each."""
        img = np.full((self.map.nx, self.map.ny, 3), (60, 60, 60), np.uint8)
        img[self.map.explored] = (200, 215, 225)
        img[~self.map.valid] = (20, 20, 20)
        img[self.map.viable() & ~self.map.explored] = (40, 120, 230)
        for o in self.map.objects.values():
            img[self.map.footprint(o["box"]) & ~self.map.explored] = (170, 90, 40)
        img = img[::-1, ::-1]
        img = cv2.resize(img, (int(size * self.map.ny / self.map.nx), size), interpolation=cv2.INTER_NEAREST)
        w = img.shape[1]

        def px(p):
            p = np.asarray(p, float)
            k = int(np.argmin(np.where(self.map.floors <= p[2] + 0.02, p[2] - self.map.floors, np.inf)))
            row = self.map.row_of(p[0], k)
            col = int(np.clip((p[1] - self.map.y0) / (self.map.centers[0, 1, 1] - self.map.centers[0, 0, 1]), 0, self.map.ny - 1))
            return (int((self.map.ny - 1 - col + 0.5) * w / self.map.ny), int((self.map.nx - 1 - row + 0.5) * size / self.map.nx))

        if self.plan and self.plan.get("cam") is not None:
            a = px(self.plan["cam"])
            if self.plan.get("look") is not None:
                cv2.line(img, a, px(self.plan["look"]), PLAN_BGR, 1, cv2.LINE_AA)
            cv2.circle(img, a, 6, PLAN_BGR, 2, cv2.LINE_AA)
        cv2.circle(img, px(self.env.wrist_pose()[:3, 3]), 4, (0, 255, 255), -1)
        if self.found is not None:
            b = self.found["box"]
            cv2.circle(img, px(np.r_[b["center"], b["z"][0]]), 7, (0, 255, 0), 2)
        return img


class ShelfGreedy(ShelfMixin, GreedyPlanner):
    pass


class ShelfWeighted(ShelfMixin, WeightedPlanner):
    def _region(self, box, relation):
        return region(self.map.centers, box, relation) & (self.map.level == self.map.level_of(box))

    def relation_of_find(self):
        """infer_relation() with only the objects on the target's level. A target inside an object's
        footprint counts as under it even when it was seen without the lift (through a gap or from the side)."""
        if self.found is None:
            return None
        k = self.map.level_of(self.found["box"])
        box0 = {n: b for n, b in self.box0.items() if self.map.level_of(b) == k}
        cats = {n: self.map.objects[n]["category"] for n in box0}
        moved = {n: True for n in box0}
        return infer_relation(self.found["box"], box0, cats, moved)

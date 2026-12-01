"""Arm motion in front of the shelf (views only; lifts come later).

Same Cartesian servoing and inflated-box collision check as greedy_search.motion, with the shelf's
boards and panels in the collision scene (env.get_collision_scene()). Two additions:

- IK check. A view only counts if the Panda can actually hold that camera pose without touching
  anything: damped least-squares IK on the wrist camera (6-D pose) and shelf_env.reach's clearance
  test, on reach's private copy of the model. Near the shelf, many poses that the box check
  accepts are out of reach or put the elbow into a board.
- Posture. Before a move, the IK solution becomes the OSC controller's null-space posture, so the
  arm heads for that configuration instead of winding its joints into their limits (the same
  thing shelf_env does for its home pose).

Routing: a blocked straight path backs out in front of the shelf with the current orientation,
moves across there (turning to the goal orientation), and goes straight in. Views keep the camera
roll close to the shelf home pose (look_ref), whose hand has its wide side horizontal.
"""
import mujoco
import numpy as np

from greedy_search.motion import CLOSE, OPEN, Motion, _corners, _overlap, look_at_R

PARK_Y = (0.47, 0.54)       # m, parking spots on the table beside the shelf (both sides)
PARK_X = (-0.44, -0.38, -0.32, -0.26, -0.20)
EDGE_STEP = 0.06            # rad between collision checks along a joint-space edge
RRT_EPS = 0.35              # rad, RRT step
RRT_ITERS = 1500
OUT_GAP = 0.04              # m extra margin when backing out in front of the shelf
IK_ITERS = 150
PICK_TRIES = 3                  # suction approaches tried per pick when the cup does not attach
IK_POS_TOL = 0.006          # m
IK_ANG_TOL = np.deg2rad(3)
CV_TO_MJ = np.diag([1.0, -1.0, -1.0])    # OpenCV camera axes <-> MuJoCo camera axes


READY = np.array([0.0, 0.196, 0.0, -2.618, 0.0, 2.94, 0.785])   # robosuite's Panda start posture (IK seed)


class ShelfMotion(Motion):
    def __init__(self, env, on_step):
        from shelf_env.reach import Reach
        if env._reach is None:
            env._reach = Reach(env)
        self.env, self.reach = env, env._reach
        self.reach.sync()
        self.cam_id = self.reach.m.camera("robot0_eye_in_hand").id
        self.cam_body = self.reach.m.cam_bodyid[self.cam_id]
        self._ik_cache = {}
        self.unreachable = set()                     # objects with no suction approach (not offered for lifts again)
        self.shelf_spots = None                      # planner hook: (name, box) -> [(dx, dy)] on its own level
        self.R_down = env.wrist_pose()[:3, :3]       # look reference for the hub (super() sets it again)
        self.q_hub = self._hub()
        if self.q_hub is not None:
            self._teleport(self.q_hub)
        super().__init__(env, on_step)
        self.look_ref = self.R_down                  # start pose = shelf home (pointing in, 20 deg down)
        self.x_out = min(self.cam_home[0], env.params.front_x - 0.20) - OUT_GAP   # camera x in front of the shelf

    # ------------------------------------------------------------ IK

    def q_now(self):
        return self.env._m()[1].qpos[self.reach.qadr].copy()

    def _margin(self, q):
        return float(np.min(np.minimum(q - self.reach.lo, self.reach.hi - q)))

    def _solve(self, cam, R_cv, seeds):
        """Collision-free IK solutions (one per seed that converges) for the wrist camera pose."""
        r = self.reach
        m, d = r.m, r.d
        R_goal = R_cv @ CV_TO_MJ
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        out = []
        for q0 in seeds:
            q = np.clip(q0, r.lo, r.hi)
            for _ in range(IK_ITERS):
                r._fk(q)
                mujoco.mj_camlight(m, d)
                p, Rm = d.cam_xpos[self.cam_id].copy(), d.cam_xmat[self.cam_id].reshape(3, 3)
                ep = cam - p
                ea = 0.5 * sum(np.cross(Rm[:, i], R_goal[:, i]) for i in range(3))
                if np.linalg.norm(ep) < IK_POS_TOL and np.linalg.norm(ea) < IK_ANG_TOL:
                    if r.clear(q):
                        out.append(q.copy())
                    break
                mujoco.mj_jac(m, d, jacp, jacr, p, self.cam_body)
                J = np.vstack([jacp[:, r.dadr], jacr[:, r.dadr]])
                dq = J.T @ np.linalg.solve(J @ J.T + 0.05 ** 2 * np.eye(6), np.r_[ep, ea])
                dq *= min(1.0, 0.2 / (np.abs(dq).max() + 1e-12))
                q = np.clip(q + dq, r.lo, r.hi)
        return out

    def _hub(self):
        """A comfortable configuration in front of the shelf (camera out front, looking in and down), from the
        Panda's usual posture: moves between distant configurations go through it. shelf_env's start pose
        (found from random IK seeds) can leave joints at their limits, and the comfortable view poses are
        usually on a different branch of the arm's IK."""
        rng = np.random.default_rng(0)
        seeds = [READY] + [np.clip(READY + rng.normal(0, 0.6, 7), self.reach.lo, self.reach.hi) for _ in range(4)]
        g, p = self.env.geom, self.env.params
        from shelf_env import config as SC
        mid = SC.TABLE_Z + g.floor_z(g.n_levels // 2)
        best = None
        for dx, dz in [(0.0, 0.0), (0.05, 0.10), (-0.05, 0.10), (0.0, -0.10), (0.05, 0.20)]:
            cam = np.array([p.front_x - 0.22 + dx, p.center_y, mid + 0.15 + dz])
            look = np.array([p.front_x + 0.10, p.center_y, mid])
            for q in self._solve(cam, look_at_R(cam, look, self.R_down), seeds):
                if best is None or self._margin(q) > self._margin(best):
                    best = q
        return best

    def _teleport(self, q):
        """Start pose: set the arm's joints (before the search starts) and make it the controller's posture,
        as shelf_env does for its own home pose."""
        from shelf_env.reach import JOINTS
        m, d = self.env._m()
        for j, v in zip(JOINTS, q):
            d.qpos[m.joint(j).qposadr[0]] = v
            d.qvel[m.joint(j).dofadr[0]] = 0.0
        self.env._env.sim.forward()
        ctrl = self.env._env.env.robots[0].controller
        ctrl.update_initial_joints(np.array(q))
        ctrl.update(force=True)
        ctrl.reset_goal()

    def ik_view(self, cam, R_cv):
        """Collision-free joint angles holding the wrist camera at `cam` with rotation `R_cv`, closest to the
        current joints, or None."""
        key = (tuple(np.round(cam, 4)), tuple(np.round(R_cv, 4).ravel()))
        if key not in self._ik_cache:
            q_now = self.q_now()
            seeds = [q_now] + ([self.q_hub] if self.q_hub is not None else []) + [READY]
            sols = self._solve(np.asarray(cam, float), R_cv, seeds)
            self._ik_cache[key] = min(sols, key=lambda q: np.abs(q - q_now).max()) if sols else None
        return self._ik_cache[key]

    def view_reachable(self, cam_goal, look_at):
        return self.ik_view(np.asarray(cam_goal, float), look_at_R(cam_goal, look_at, self.look_ref)) is not None

    def _set_posture(self, q):
        ctrl = self.env._env.env.robots[0].controller
        ctrl.update_initial_joints(np.asarray(q))

    # ------------------------------------------------------------ moves

    def go_view(self, cam_goal, look_at):
        """Joint-space path to the IK solution (collision-checked with reach.clear), followed with the OSC
        controller: Cartesian waypoints from forward kinematics along the path, the posture moving with them.
        The path is straight, through the hub configuration, or from RRT-Connect (see _plan). Falls back to Cartesian routing (back out, across, in) when there is no IK solution."""
        cam_goal = np.asarray(cam_goal, float)
        R = look_at_R(cam_goal, look_at, self.look_ref)
        q1 = self.ik_view(cam_goal, R)
        path = self._plan(q1, allow=(self.held["name"],) if self.held else ()) if q1 is not None else None
        if path is None:
            return self._go_cartesian(cam_goal, R)
        for i, q in enumerate(path):
            last = i == len(path) - 1
            self._set_posture(q)
            p, Rw = self._fk_cam(q)
            self._servo(cam_goal if last else p, R if last else Rw, OPEN, tol=0.012 if last else 0.03,
                        ang_tol=np.deg2rad(5 if last else 12))
            if self.stopped:
                return False
        return self._close_to(cam_goal, R)

    def _joint_path(self, q0, q1, step=0.12, allow=()):
        """Joint waypoints from q0 to q1 (at most `step` rad per joint apart), or None if one is not clear."""
        n = max(1, int(np.ceil(np.abs(q1 - q0).max() / step)))
        path = [q0 + s * (q1 - q0) for s in np.linspace(0, 1, n + 1)[1:]]
        return path if all(self.reach.clear(q, allow) for q in path) else None

    def _edge_ok(self, a, b, allow=(), step=EDGE_STEP):
        n = max(1, int(np.ceil(np.abs(b - a).max() / step)))
        return all(self.reach.clear(a + s * (b - a), allow) for s in np.linspace(0, 1, n + 1)[1:])

    def _plan(self, q1, allow=()):
        """Collision-free joint path from now to q1: straight, through the hub, or RRT-Connect (shortcut),
        checked with reach.clear. Waypoints at most 0.12 rad apart; None if no path was found."""
        self.reach.sync()
        q0 = self.q_now()
        if not self.reach.clear(q1, allow):
            return None
        if self._edge_ok(q0, q1, allow):
            nodes = [q0, q1]
        elif self.q_hub is not None and self._edge_ok(q0, self.q_hub, allow) and self._edge_ok(self.q_hub, q1, allow):
            nodes = [q0, self.q_hub, q1]
        else:
            nodes = self._rrt(q0, q1, allow)
            if nodes is None:
                return None
        out = []
        for a, b in zip(nodes[:-1], nodes[1:]):
            n = max(1, int(np.ceil(np.abs(b - a).max() / 0.12)))
            out += [a + s * (b - a) for s in np.linspace(0, 1, n + 1)[1:]]
        return out

    def _rrt(self, q0, q1, allow=()):
        """RRT-Connect in joint space (reach.clear as the collision test), then random shortcuts."""
        r, rng = self.reach, np.random.default_rng(int(1000 * abs(q0.sum())) % 2 ** 32)
        trees = [([q0], [-1]), ([q1], [-1])]

        def steer(a, b):
            d = b - a
            n = np.abs(d).max()
            return b if n <= RRT_EPS else a + d * (RRT_EPS / n)

        def nearest(T, q):
            return int(np.argmin([np.abs(x - q).max() for x in T]))

        def trace(T, P, i):
            out = []
            while i != -1:
                out.append(T[i])
                i = P[i]
            return out

        for it in range(RRT_ITERS):
            (Ta, Pa), (Tb, Pb) = trees
            qr = self.q_hub if (self.q_hub is not None and rng.random() < 0.1) else rng.uniform(r.lo, r.hi)
            i = nearest(Ta, qr)
            qn = steer(Ta[i], qr)
            if self._edge_ok(Ta[i], qn, allow):
                Ta.append(qn)
                Pa.append(i)
                j = nearest(Tb, qn)
                q = Tb[j]
                while True:
                    qs = steer(q, qn)
                    if not self._edge_ok(q, qs, allow):
                        break
                    Tb.append(qs)
                    Pb.append(j)
                    j, q = len(Tb) - 1, qs
                    if np.abs(q - qn).max() < 1e-9:
                        pa, pb = trace(Ta, Pa, len(Ta) - 1)[::-1], trace(Tb, Pb, j)
                        path = pa + pb[1:]
                        if trees[0][0][0] is not q0:                  # trees were swapped: reverse
                            path = path[::-1]
                        return self._shortcut(path, allow, rng)
            trees.reverse()
        return None

    def _shortcut(self, path, allow, rng, tries=40):
        path = list(path)
        for _ in range(tries):
            if len(path) < 3:
                break
            i, j = sorted(rng.choice(len(path), 2, replace=False))
            if j - i > 1 and self._edge_ok(path[i], path[j], allow):
                path = path[:i + 1] + path[j:]
        return path

    def _follow(self, path, grip, last_tol=0.012, until=None):
        """Track a joint path with the OSC controller (camera waypoints from FK, posture along the path)."""
        for i, q in enumerate(path):
            last = i == len(path) - 1
            self._set_posture(q)
            p, Rw = self._fk_cam(q)
            self._servo(p, Rw, grip, tol=last_tol if last else 0.03, ang_tol=np.deg2rad(5 if last else 12))
            if self.stopped or (until is not None and until()):
                return False
        p, Rw = self._fk_cam(path[-1])
        return self._close_to(p, Rw, tol=max(last_tol, 0.02))

    def _fk_cam(self, q):
        """Wrist camera (position, OpenCV rotation) for joint angles q, on reach's model copy."""
        r = self.reach
        r._fk(q)
        mujoco.mj_camlight(r.m, r.d)
        return r.d.cam_xpos[self.cam_id].copy(), r.d.cam_xmat[self.cam_id].reshape(3, 3) @ CV_TO_MJ

    def _go_cartesian(self, cam_goal, R):
        start, R0 = self.env.wrist_pose()[:3, 3].copy(), self._R_now()
        if self._segment_clear(start, cam_goal, R):
            route = [(cam_goal, R)]
        else:
            route = [(np.r_[self.x_out, start[1:]], R0), (np.r_[self.x_out, cam_goal[1:]], R), (cam_goal, R)]
        for p, Rw in route:
            self._servo(p, Rw, OPEN, tol=0.012 if p is cam_goal else 0.02)
            if self.stopped:
                return False
        return self._close_to(cam_goal, R)

    def _segment_clear(self, a, b, R, n=15):
        return not any(self._hits(a + s * (b - a), R) for s in np.linspace(0, 1, n))

    # ------------------------------------------------------------ lifts

    def _tool_ik(self, pos, axis, wide, allow=(), penetration=None, seeds=None):
        """reach.ik for the grip site (tool tip at pos, tool along axis, hand's wide side along wide), cleared."""
        r = self.reach
        seeds = seeds if seeds is not None else [self.q_now()] + ([self.q_hub] if self.q_hub is not None else []) + [READY]
        q = r.ik(pos, axis, seeds, wide)
        return q if q is not None and r.clear(q, allow, penetration=penetration) else None

    def _approaches(self, name):
        """(q_pre, q_contact, axis, wide) of each reachable suction approach to `name` (shelf_env.reach's
        pitches and azimuths, from above first), with everything else in place."""
        from shelf_env import config as SC
        from shelf_env.reach import CONTACT_PENETRATION
        r = self.reach
        r.sync()
        box = self.env.object_box(name)
        az_base = np.arctan2(box["center"][1] - SC.ROBOT_BASE[1], box["center"][0] - SC.ROBOT_BASE[0])
        for pitch in SC.REACH_PITCHES[::-1]:                          # from above first: carrying out is easier
            for az in ((az_base, 0.0) if pitch < 90 else (az_base,)):
                pre, contact, axis = r.approach(name, pitch, az)
                for wide in r.rolls(axis):
                    q_pre = self._tool_ik(pre, axis, wide)
                    if q_pre is None:
                        continue
                    q_c = self._tool_ik(contact, axis, wide, allow=(name,), penetration=CONTACT_PENETRATION, seeds=[q_pre])
                    if q_c is not None:
                        yield q_pre, q_c, axis, wide
                        break                                     # one roll per (pitch, az)

    def pick(self, name):
        """Suction pick on the shelf: to the pre-contact pose, along the approach with suction on until the
        object attaches, straight back out. If the cup does not attach (e.g. from above, over an open bin),
        the next approach is tried, up to PICK_TRIES. Returns True if it is held."""
        tried = 0
        for appr in self._approaches(name):
            tried += 1
            ok = self._pick_with(name, *appr)
            if ok is not None or tried >= PICK_TRIES:
                return bool(ok)
        if tried == 0:
            self.unreachable.add(name)
            return self._fail(name, "no reachable suction approach")
        return False

    def _pick_with(self, name, q_pre, q_c, axis, wide):
        """One approach. True: held; False: failed (stop); None: no attach (try another approach)."""
        path = self._plan(q_pre)
        if path is None:
            return self._fail(name, "no collision-free path to the approach")
        if not self._follow(path, OPEN, last_tol=0.01):
            return self._fail(name, f"did not reach the approach (off by {np.linalg.norm(self._fk_cam(q_pre)[0] - self.env.wrist_pose()[:3, 3]):.3f} m)")
        n = max(2, int(np.ceil(np.abs(q_c - q_pre).max() / 0.03)))
        self._follow([q_pre + s * (q_c - q_pre) for s in np.linspace(0, 1, n + 1)[1:]] + [q_c + 0.3 * (q_c - q_pre)],
                     CLOSE, last_tol=0.005, until=lambda: self.env.held_object is not None)
        if self.env.held_object != name:
            got = self.env.held_object
            for _ in range(4):
                self._step([0, 0, 0, 0, 0, 0, OPEN])
            self._follow([q_pre], OPEN)
            self._fail(name, f"no attach (touched {got})")
            return None if got is None else False
        box = self.env.object_box(name)
        tip = self.env.eef_pos()
        bottom = np.r_[box["center"], box["z"][0]]
        self.held = {"name": name, "box": box, "axis": axis, "wide": wide, "tip_from_bottom": tip - bottom, "q_pre": q_pre, "q_c": q_c,
                     "above_bottom": tip[2] - box["z"][0], "offset": tip[:2] - box["center"]}
        n = max(2, int(np.ceil(np.abs(q_c - q_pre).max() / 0.06)))
        self._follow([self.q_now() + s * (q_pre - self.q_now()) for s in np.linspace(0, 1, n + 1)[1:]], CLOSE)
        return self.env.held_object == name

    def _fail(self, name, why):
        self.last_fail = why
        print(f"    pick {name}: {why}", flush=True)
        return False

    def park_spots(self):
        return [(x, sy * y) for sy in (1, -1) for x in PARK_X for y in PARK_Y]

    def park_choice(self, spots, box, name, margin=0.02, in_area=False):
        """(spot, 0) for the first table spot beside the shelf where `box` fits, clear of everything else."""
        others = [b for n, b in self.env.get_collision_scene().items() if n != name]
        for spot in self.park_spots():
            rect = {"center": np.asarray(spot, float), "yaw": box["yaw"], "half": box["half"]}
            cs = _corners(rect)
            on_table = np.all(np.abs(cs[:, 0]) <= 0.48) and np.all(np.abs(cs[:, 1]) <= 0.58)
            if on_table and not any(_overlap(rect, b, margin) for b in others):
                return tuple(spot), 0.0
        return None

    def place(self, spots, in_area=False):
        """Set the held object down at a free spot beside the shelf (tool kept on its grasp axis, or tilted
        toward straight down), release, back up. Returns the spot or None (still holding it)."""
        from shelf_env import config as SC
        h = self.held
        name = h["name"]
        r = self.reach
        others = [b for n, b in self.env.get_collision_scene().items() if n != name]
        free = [sp for sp in self.park_spots()
                if not any(_overlap({"center": np.asarray(sp, float), "yaw": h["box"]["yaw"], "half": h["box"]["half"]}, b, 0.02)
                           for b in others)]
        for spot in free:
            ground = np.r_[spot, SC.TABLE_Z + 0.008]
            for axis, wide in [(h["axis"], h["wide"])]:              # keep the grasp orientation: the offset holds
                tip = ground + h["tip_from_bottom"]
                q_put = self._tool_ik(tip, axis, wide, allow=(name,))
                q_above = self._tool_ik(tip + np.r_[0, 0, 0.08], axis, wide, allow=(name,)) if q_put is not None else None
                if q_above is None:
                    print(f"    place {name} at {spot}: no IK", flush=True)
                    continue
                path = self._plan(q_above, allow=(name,))
                if path is None:
                    print(f"    place {name} at {spot}: no path", flush=True)
                    continue
                self._follow(path, CLOSE, last_tol=0.02)
                n = max(2, int(np.ceil(np.abs(q_put - q_above).max() / 0.04)))
                self._follow([q_above + s * (q_put - q_above) for s in np.linspace(0, 1, n + 1)[1:]], CLOSE, last_tol=0.008)
                for _ in range(8):
                    self._step([0, 0, 0, 0, 0, 0, OPEN])
                self.held = None
                self._follow([q_above], OPEN, last_tol=0.02)
                return spot
        if self.shelf_spots is not None:
            spot = self._relocate(self.shelf_spots(name, h["box"]))
            if spot is not None:
                return spot
        return self._put_back()

    def _relocate(self, offsets):
        """No table spot works: set the held object down elsewhere on its own level, on floor already searched.
        offsets: [(dx, dy)] from the planner (where it fits); the pick's approach is shifted by each in turn.
        Returns the new centre or None (still holding it)."""
        from shelf_env.reach import CONTACT_PENETRATION
        h = self.held
        name = h["name"]
        p_pre, p_c = self.reach.tool(h["q_pre"])[0], self.reach.tool(h["q_c"])[0]
        for dx, dy in offsets:
            off = np.r_[dx, dy, 0.0]
            q_pre = self._tool_ik(p_pre + off, h["axis"], h["wide"], allow=(name,), seeds=[h["q_pre"], self.q_now()])
            if q_pre is None:
                continue
            q_c = self._tool_ik(p_c + off, h["axis"], h["wide"], allow=(name,), penetration=CONTACT_PENETRATION, seeds=[q_pre])
            if q_c is None:
                continue
            path = self._plan(q_pre, allow=(name,))
            if path is None:
                continue
            print(f"    place {name}: moved aside on its level by ({dx:+.2f}, {dy:+.2f})", flush=True)
            self._set_down(path, q_pre, q_c)
            return tuple(np.round(np.asarray(h["box"]["center"]) + [dx, dy], 2))
        return None

    def _set_down(self, path, q_pre, q_c):
        """Along `path` to q_pre, in to q_c, release, back out to q_pre."""
        if path is not None:
            self._follow(path, CLOSE, last_tol=0.02)
            n = max(2, int(np.ceil(np.abs(q_c - q_pre).max() / 0.03)))
            self._follow([q_pre + s * (q_c - q_pre) for s in np.linspace(0, 1, n + 1)[1:]], CLOSE, last_tol=0.008)
        for _ in range(8):
            self._step([0, 0, 0, 0, 0, 0, OPEN])
        self.held = None
        self._follow([q_pre], OPEN, last_tol=0.02)

    def _put_back(self):
        """No parking spot works: put the held object back where it was picked (the way it came out), release.
        Returns None (not parked)."""
        h = self.held
        name = h["name"]
        print(f"    place {name}: no spot, putting it back", flush=True)
        self._set_down(self._plan(h["q_pre"], allow=(name,)), h["q_pre"], h["q_c"])
        return None

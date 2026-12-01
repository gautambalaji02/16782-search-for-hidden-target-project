"""Reachability of suction poses on the shelf: IK + collision checks for the Panda.

For an object, a suction approach is a tool axis a (pitch below horizontal, azimuth) and the
point where a line through the object's box centre along -a enters the box (pitch 0: the middle
of its front face; 90: the middle of its top). It is reachable if, from some IK seed,
  pre-contact  tool tip REACH_STANDOFF back along a: arm clear of everything by REACH_CLEARANCE
  contact      tool tip at the surface: clear of everything except the object itself (fingertips)
Pitches REACH_PITCHES are tried, each with the azimuth from the robot base and with +x (straight
into the shelf). The target is checked with its cover (hider / occluder) ignored, i.e. as it is
once the cover has been moved away, which is what a planner has to do first.

IK: damped least squares on the grip site, 5-D (position + tool axis; roll about the axis is
free, as for a suction cup), within joint limits, on a private copy of the model. Inside a
shelf the hand's roll matters (it is 20 cm wide, 6.4 cm thick), so reachable() also fixes it:
wide side horizontal first, then vertical.

Reachable zones (zone_maps): the same test for a probe object moved over a grid on each level,
for "flat" and "tall" objects; the layout only places objects where their class is reachable.
Map them with  python -m shelf_env.tools.reach_map
"""
import copy

import mujoco
import numpy as np

from shelf_env import config as C

JOINTS = [f"robot0_joint{i}" for i in range(1, 8)]
MOVING_PREFIX = ("robot0_link", "robot0_right_hand", "gripper0_")
CONTACT_PENETRATION = 0.002             # m allowed at the contact pose (see Reach.clear)


class Reach:
    def __init__(self, env):
        self.env = env
        m = env._m()[0]
        self.m = copy.deepcopy(m)
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.joint(j).qposadr[0] for j in JOINTS])
        self.dadr = np.array([self.m.joint(j).dofadr[0] for j in JOINTS])
        self.lo = np.array([self.m.joint(j).range[0] for j in JOINTS])
        self.hi = np.array([self.m.joint(j).range[1] for j in JOINTS])
        body = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(self.m.nbody)]
        self.moving = np.array([body[self.m.geom_bodyid[g]].startswith(MOVING_PREFIX) for g in range(self.m.ngeom)])
        self.robot = np.array([body[self.m.geom_bodyid[g]].startswith(("robot0_", "gripper0_", "mount0_"))
                               for g in range(self.m.ngeom)])
        self.m.geom_margin[self.moving] = C.REACH_CLEARANCE
        self.site = self.m.site("gripper0_grip_site").id
        self.rng = np.random.default_rng(0)
        self.sync()
        hand = self.d.body("gripper0_right_gripper").xpos
        R = self.d.site_xmat[self.site].reshape(3, 3)
        v = self.d.site_xpos[self.site] - hand
        self.axis_local = R.T @ (v / np.linalg.norm(v))          # tool axis in the grip-site frame
        self.q_home = None

    def sync(self):
        """Copy the scene state (object poses, robot) from the environment."""
        d = self.env._m()[1]
        self.d.qpos[:] = d.qpos
        self.m.body_pos[:] = self.env._m()[0].body_pos             # the shelf fixture is moved per params
        self.m.body_quat[:] = self.env._m()[0].body_quat
        mujoco.mj_kinematics(self.m, self.d)

    # ------------------------------------------------------------ kinematics

    def _fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def tool(self, q):
        self._fk(q)
        R = self.d.site_xmat[self.site].reshape(3, 3)
        return self.d.site_xpos[self.site].copy(), R @ self.axis_local

    def ik(self, pos, axis, seeds, wide=None, signed=False):
        """Joint angles putting the tool tip at `pos` with the tool along `axis`, or None.

        wide: direction (perpendicular to axis) for the hand's wide side (the grip site's x axis,
        20 cm across the fingers; the hand is 6.4 cm thick along its y). None leaves the roll
        free. Inside a shelf it matters: with the wide side vertical the hand hits the boards.
        signed: use `wide` exactly (otherwise either sign, whichever is closer to the seed)."""
        axis = np.asarray(axis, float) / np.linalg.norm(axis)
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for q0 in seeds:
            q = np.clip(np.array(q0, float), self.lo, self.hi)
            w = None
            for _ in range(C.REACH_ITERS):
                p, a = self.tool(q)
                ep, ea = pos - p, np.cross(a, axis)
                R = self.d.site_xmat[self.site].reshape(3, 3)
                ok_w = True
                if wide is not None:
                    if w is None:                                      # either sign of the wide axis will do
                        w = np.asarray(wide, float) * (1.0 if signed or R[:, 0] @ wide >= 0 else -1.0)
                    ea = ea + np.cross(R[:, 0], w)
                    ok_w = np.degrees(np.arccos(np.clip(R[:, 0] @ w, -1, 1))) < 5.0
                if np.linalg.norm(ep) < C.REACH_POS_TOL and ok_w and \
                        np.degrees(np.arccos(np.clip(a @ axis, -1, 1))) < C.REACH_ANGLE_TOL:
                    return q
                mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.site)
                Jr = jacr[:, self.dadr] if wide is not None else (np.eye(3) - np.outer(a, a)) @ jacr[:, self.dadr]
                J = np.vstack([jacp[:, self.dadr], Jr])
                dq = J.T @ np.linalg.solve(J @ J.T + 0.05 ** 2 * np.eye(6), np.concatenate([ep, ea]))
                dq *= min(1.0, 0.2 / (np.abs(dq).max() + 1e-12))
                q = np.clip(q + dq, self.lo, self.hi)
        return None

    @staticmethod
    def rolls(axis):
        """Hand wide-side directions to try for a tool axis: horizontal first, then the other one."""
        h = np.cross(axis, [0.0, 0.0, 1.0])
        if np.linalg.norm(h) < 1e-6:                                   # straight down: any horizontal
            h = np.array([0.0, 1.0, 0.0])
        h /= np.linalg.norm(h)
        return [h, np.cross(axis, h)]

    def clear(self, q, allow=(), penetration=None):
        """No contact between moving robot geoms and anything but `allow` bodies.

        penetration=None: closer than REACH_CLEARANCE counts (pre-contact poses).
        penetration=d:    only overlapping by more than d counts (the contact pose: a suction
                          cup on a 1 cm object is bound to come within millimetres of the board)."""
        self._fk(q)
        mujoco.mj_collision(self.m, self.d)
        allow_ids = {self.env._body_id(n) for n in allow}
        for c in self.d.contact[:self.d.ncon]:
            if penetration is not None and c.dist > -penetration:
                continue
            g1, g2 = c.geom1, c.geom2
            if self.moving[g1] == self.moving[g2]:
                continue                                               # robot-robot or scene-scene
            other = g2 if self.moving[g1] else g1
            if self.robot[other]:
                continue                                               # base / mount
            b = self.m.geom_bodyid[other]
            while b not in allow_ids and self.m.body_parentid[b] != 0:
                b = self.m.body_parentid[b]
            if b not in allow_ids:
                return False
        return True

    def seeds(self, n=C.REACH_SEEDS):
        """IK seeds: the home pose, perturbations of it, and one uniform random configuration."""
        if self.q_home is None:
            return [self.rng.uniform(self.lo, self.hi) for _ in range(n)]
        out = [self.q_home]
        out += [np.clip(self.q_home + self.rng.normal(0, 0.5, 7), self.lo, self.hi) for _ in range(n - 2)]
        return out + [self.rng.uniform(self.lo, self.hi)]

    # ------------------------------------------------------------ queries

    def approach(self, name, pitch_deg, az):
        """(pre-contact point, contact point, tool axis) for a suction approach to object `name`."""
        box = self.env.object_box(name)
        p, a = np.deg2rad(pitch_deg), az
        axis = np.array([np.cos(p) * np.cos(a), np.cos(p) * np.sin(a), -np.sin(p)])
        c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
        local = np.array([c * axis[0] + s * axis[1], -s * axis[0] + c * axis[1], axis[2]])
        half = np.array([*box["half"], (box["z"][1] - box["z"][0]) / 2])
        t = min(h / abs(v) for h, v in zip(half, local) if abs(v) > 1e-9)
        centre = np.array([*box["center"], (box["z"][0] + box["z"][1]) / 2])
        contact = centre - t * axis
        return contact - C.REACH_STANDOFF * axis, contact - 0.002 * axis, axis

    def reachable(self, name, ignore=()):
        """(pitch, az) of the first reachable suction approach to `name`, or None."""
        box = self.env.object_box(name)
        az_base = np.arctan2(box["center"][1] - C.ROBOT_BASE[1], box["center"][0] - C.ROBOT_BASE[0])
        for pitch in C.REACH_PITCHES:
            for az in ((az_base, 0.0) if pitch < 90 else (az_base,)):
                pre, contact, axis = self.approach(name, pitch, az)
                for k, wide in enumerate(self.rolls(axis)):
                    q_pre = self.ik(pre, axis, self.seeds(), wide)
                    if q_pre is None or not self.clear(q_pre, ignore):
                        continue
                    q_c = self.ik(contact, axis, [q_pre], wide)
                    if q_c is not None and self.clear(q_c, tuple(ignore) + (name,), penetration=CONTACT_PENETRATION):
                        return pitch, float(az), ("flat", "upright")[k]
        return None

    def unreachable(self, lay):
        """Objects (and the target) with no suction pose that clears the SHELF, other objects ignored.

        This is the shelf-geometry test (are the gaps / depth workable for the arm?). Whether an
        object can be reached with everything else in place depends on clearing the way first,
        which is the planner's job; see direct_reachable()."""
        everything = tuple(lay.placements)
        return [name for name in lay.placements if self.reachable(name, everything) is None]

    def direct_reachable(self, lay):
        """Can the target be reached once only its cover (if any) is removed, with every other object in place?"""
        ignore = (lay.cover,) if lay.cover else ()
        return self.reachable(lay.target, ignore) is not None

    def home(self):
        """A start pose: tool 30 cm in front of the shelf's middle level, pointing into it, 20 deg down."""
        g, p = self.env.geom, self.env.params
        k = g.n_levels // 2
        pos = np.array([p.front_x - 0.22, p.center_y, C.TABLE_Z + g.floor_z(k) + 0.75 * g.gaps[k]])
        pitch = np.deg2rad(20)
        axis = np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
        cam = self.m.camera("robot0_eye_in_hand").id
        ready = np.array([0.0, 0.196, 0.0, -2.618, 0.0, 2.94, 0.785])   # the Panda's usual ready posture
        seeds = [self.d.qpos[self.qadr].copy(), ready] + [self.rng.uniform(self.lo, self.hi) for _ in range(20)]
        for wide in self.rolls(axis)[:1]:                      # hand flat (wide side horizontal), both signs:
            for sign in (1.0, -1.0):                           # keep the one whose wrist image is upright
                q = self.ik(pos, axis, seeds, sign * wide, signed=True)
                loose = tuple(self.env.all_objects) + tuple(self.env.all_targets) + tuple(self.env._probes)
                if q is None or not self.clear(q, loose):              # objects: LIBERO's reset spots, moved by the layout next
                    continue
                self._fk(q)
                mujoco.mj_camlight(self.m, self.d)
                if self.d.cam_xmat[cam].reshape(3, 3)[2, 1] > 0:   # camera y (image up) points up in the world
                    self.q_home = q
                    return q
        return self.q_home


# ---------------------------------------------------------------- reachable zones per level

ZONE_PROBES = {"flat": "eraser", "tall": "milk"}     # object class -> probe category
TALL = 0.09                                          # m: objects at least this tall are "tall" (front approach works;
                                                     #    the hand is 6.4 cm thick, plus clearance)
ZONE_GRID = (6, 9)                                   # (depth, across) cells per level


def object_class(height):
    return "tall" if height >= TALL else "flat"


def zone_maps(env, grid=ZONE_GRID):
    """{class: {level: (xs, ys, ok)}}: where on each level a probe of that class has a reachable suction
    pose, with only the shelf and table as obstacles. xs: depth positions (front to back), ys: across."""
    from shelf_env import layout as L
    out = {}
    for cls, probe in ZONE_PROBES.items():
        name = L.instance(probe)
        fp = env._fps[name]
        out[cls] = {}
        for k in range(env.geom.n_levels):
            box = L.LevelBox(env.params, env.geom, k)
            hx, hy = fp.half
            xs = np.linspace(box.x0 + hx + 0.005, box.x1 - hx - 0.005, grid[0])
            ys = np.linspace(box.y0 + hy + 0.005, box.y1 - hy - 0.005, grid[1])
            ok = np.zeros(grid, bool)
            for i, x in enumerate(xs):
                for j, y in enumerate(ys):
                    lay = L.ShelfLayout(target=name, target_level=k, mode="open", levels=[[]] * env.geom.n_levels,
                                        placements={name: L.Placement(name, k, L._body_for(fp, np.array([x, y]), 0.0), 0.0)})
                    env._apply(lay)
                    env._reach.sync()
                    ok[i, j] = env._reach.reachable(name) is not None
            out[cls][k] = (xs, ys, ok)
    return out


class Zones:
    """Lookup of zone_maps: is a footprint centre at (x, y) on level k reachable for an object of this height?
    A point counts if the nearest grid cell is reachable (and it lies within the grid's extent + half a cell)."""

    def __init__(self, maps):
        self.maps = maps

    def ok(self, k, xy, height):
        xs, ys, ok = self.maps[object_class(height)][k]
        dx, dy = (xs[1] - xs[0]) if len(xs) > 1 else 1.0, (ys[1] - ys[0]) if len(ys) > 1 else 1.0
        if not (xs[0] - dx / 2 <= xy[0] <= xs[-1] + dx / 2 and ys[0] - dy / 2 <= xy[1] <= ys[-1] + dy / 2):
            return False
        return bool(ok[int(np.argmin(abs(xs - xy[0]))), int(np.argmin(abs(ys - xy[1])))])

    def fraction(self):
        return {cls: {k: float(v[2].mean()) for k, v in m.items()} for cls, m in self.maps.items()}

    def to_json(self):
        return {cls: {str(k): [v[0].tolist(), v[1].tolist(), v[2].tolist()] for k, v in m.items()}
                for cls, m in self.maps.items()}

    @classmethod
    def from_json(cls, d):
        return cls({c: {int(k): (np.array(v[0]), np.array(v[1]), np.array(v[2], bool)) for k, v in m.items()}
                    for c, m in d.items()})

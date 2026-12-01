"""Motion level: move the wrist camera to a view, pick up an object, park it.

This is the only planner code that gets the full collision scene (every obstacle's box,
env.get_collision_scene()), so the arm stays safe around objects the task planner has
not seen. It never reports what it knows: a move just succeeds or fails.

Paths are Cartesian: straight to the goal if the camera and the fingertips stay clear of
every (inflated) box, otherwise up to a safe height, across, and down. The arm is driven
with LIBERO's OSC delta-pose actions, steering the wrist camera pose.

Grasping uses the environment's simulated grasp (config.GRASP_MODE):
  suction (default): fingers closed into a probe, down onto the object just inside its edge
                     nearest the robot; first contact attaches it.
  two_finger: both fingers must touch it, then closing attaches it:
  narrow objects (short side <= STRADDLE): fingers straddle the short side, below the top
  wide objects: fingers straddle the wall at the edge nearest the robot (shorter reach;
                works for open containers like the mug and caddy too)
"""
import numpy as np
from robosuite.utils.transform_utils import mat2quat, quat2axisangle

from libero_env.config import GRASP_MODE         # robot capability: "suction" or "two_finger"

TABLE_Z = 0.90
SAFE_CAM_Z = TABLE_Z + 0.42         # camera height for transit
CARRY_EEF_Z = TABLE_Z + 0.36        # grip-site height while carrying an object
INFLATE = 0.06                      # m added around every box for path checks (hand, camera, carried object)
STRADDLE = 0.035                    # m, half-width up to which the fingers straddle an object
OPEN, CLOSE = -1.0, 1.0
ROBOT_BASE = np.array([-0.66, 0.0])
TABLE_HALF = (0.49, 0.59)           # m, kitchen table top half-size (x, y), centred at the origin
AREA_BOX = {"center": np.array([-0.10, 0.0]), "yaw": 0.0, "half": np.array([0.25, 0.40])}   # search area: parked objects stay out


class Motion:
    def __init__(self, env, on_step):
        """on_step(state) is called after every sim step; if it returns True, motion stops (target found)."""
        self.env, self.on_step = env, on_step
        T0 = env.wrist_pose()                                         # start pose: camera looks straight down
        self.R_down, self.cam_home = T0[:3, :3], T0[:3, 3].copy()
        self.eef_in_cam = self.R_down.T @ (env.eef_pos() - T0[:3, 3])
        tips = env.fingertips()
        f = self.R_down.T @ (tips[0] - tips[1])
        self.finger_in_cam = f / np.linalg.norm(f)
        self.stopped = False
        self.interruptible = True                                     # False: on_step cannot stop the current motion
        self.held = None                                              # (name, grip-site height above the object's bottom)
        self.home_before_grasp = False                                # fixes: unwind a strained arm before grasping
        self.look_ref = None                                          # fixes: R_down, views keep the start roll
        self.n_steps = 0

    # ------------------------------------------------------------ public

    def go_view(self, cam_goal, look_at):
        """Move the camera to cam_goal looking at look_at. Returns True if the pose was reached."""
        R = look_at_R(cam_goal, look_at, self.look_ref)
        for wp in self._route(cam_goal, R):
            self._servo(wp, R, OPEN, tol=0.02 if wp is not cam_goal else 0.012)
            if self.stopped:
                return False
        return self._close_to(cam_goal, R)

    def view_ok(self, cam_goal, look_at):
        """Is the goal pose clear of the collision scene (camera and fingertips)?"""
        R = look_at_R(cam_goal, look_at, self.look_ref)
        return not self._hits(cam_goal, R)

    def pick(self, name):
        """Grasp object `name` from above and lift it to carrying height. Returns True if it is attached."""
        if GRASP_MODE == "suction":
            return self._pick_suction(name)
        return self._pick_two_finger(name)

    def strained(self, margin=0.3):
        """Is any arm joint within `margin` rad of its limit? (Many tilted views can wind the wrist up.)"""
        m, d = self.env._m()
        for i in range(1, 8):
            j = m.joint(f"robot0_joint{i}")
            lo, hi = m.jnt_range[j.id]
            if m.jnt_limited[j.id] and min(d.qpos[j.qposadr[0]] - lo, hi - d.qpos[j.qposadr[0]]) < margin:
                return True
        return False

    def home(self, grip=OPEN):
        """Back to the start pose (camera straight down, above the table): the controller's posture
        term then unwinds the joints. Used before a grasp when the arm is strained."""
        self._to_safe(self.R_down, grip)
        self._servo(np.r_[self.cam_home[:2], SAFE_CAM_Z], self.R_down, grip, tol=0.02)
        self._servo(self.cam_home, self.R_down, grip, tol=0.02)

    def _pick_suction(self, name):
        """Suction-style: fingers closed into a probe, straight down just inside the edge nearest the
        robot until it touches the object (contact attaches it; see SearchEnv._update_grasp)."""
        if self.home_before_grasp:                                    # fixes: start every grasp from an unwound arm
            self.home(OPEN)
        scene = self.env.get_collision_scene()
        box = scene[name]
        top, bottom = box["z"][1], box["z"][0]
        c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
        axes = [np.array([c, s]), np.array([-s, c])]
        edges = [(box["center"] + sgn * box["half"][i] * axes[i], -sgn * axes[i], box["half"][i])
                 for i in (0, 1) for sgn in (1, -1)]
        if self.home_before_grasp:                                    # fixes: keep the hand clear of tall neighbours
            (cx, cy), angle = self._grasp_choice(name, box, edges, scene)
        else:
            p, inward, half = min(edges, key=lambda e: np.linalg.norm(e[0] - ROBOT_BASE))
            (cx, cy), angle = p + inward * min(0.01, 0.5 * half), box["yaw"]   # 1 cm inside the edge (rim or top)
        R = self._R_fingers(angle)
        grip = OPEN if self.home_before_grasp else CLOSE                # fixes: suction off until the final descent
        self._to_safe(R, grip)
        above = self._servo_eef([cx, cy, CARRY_EEF_Z], R, grip, tol=0.02)
        above = self._servo_eef([cx, cy, top + 0.04], R, grip, tol=0.01) and above
        if self.home_before_grasp and not above:                      # did not get there: do not dive from elsewhere
            self._servo_eef([*self.env.eef_pos()[:2], CARRY_EEF_Z], R, OPEN, tol=0.03)
            return False
        self._servo_eef([cx, cy, bottom + 0.005], R, CLOSE, tol=0.005, vmax=0.2)   # stops on contact
        if self.env.held_object != name:                              # missed, or touched something else first
            for _ in range(4):
                self._step([0, 0, 0, 0, 0, 0, OPEN])
            self._servo_eef([cx, cy, top + 0.08], R, OPEN, tol=0.02)
            return False
        eef = self.env.eef_pos()
        self.held = {"name": name, "above_bottom": eef[2] - bottom, "offset": eef[:2] - box["center"], "box": box}
        self._servo_eef([cx, cy, CARRY_EEF_Z], R, CLOSE, tol=0.02)
        return True

    def _grasp_choice(self, name, box, edges, scene):
        """Suction point (top centre, or 1 cm inside one of the 4 edges) and hand rotation that keep the hand, a
        ~22 cm bar across the fingers, farthest from objects standing higher than this one, turning the
        wrist at most 45 deg from the start pose; ties go to the point nearest the robot. Returns ((x, y), finger angle)."""
        tall = [b for n, b in scene.items() if n != name and b["z"][1] > box["z"][1] + 0.02]
        best = None
        points = [np.asarray(box["center"], float)] + [p + inward * min(0.01, 0.5 * half) for p, inward, half in edges]
        for q in points:                                              # the top centre (a closed top on every hider) or an edge
            f = self.R_down @ self.finger_in_cam
            f0 = np.arctan2(f[1], f[0])
            for a in f0 + np.deg2rad(np.arange(-45, 46, 15)):          # at most 45 deg of wrist turn from the start pose
                bar = q + np.outer(np.linspace(-0.11, 0.11, 9), [np.cos(a), np.sin(a)])
                clear = min((_edge_dist(pt, b) for b in tall for pt in bar), default=1.0)
                cost = -min(clear, 0.08) + 0.3 * np.linalg.norm(q - ROBOT_BASE)
                if best is None or cost < best[0]:
                    best = (cost, q, a)
        return best[1], best[2]

    def _pick_two_finger(self, name):
        box = self.env.get_collision_scene()[name]
        top, bottom = box["z"][1], box["z"][0]
        short = int(np.argmin(box["half"]))
        c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
        axes = [np.array([c, s]), np.array([-s, c])]                  # the box's own x and y axes
        if box["half"][short] <= STRADDLE:                            # narrow: fingers either side of the whole object
            cx, cy = box["center"]
            angle = np.arctan2(axes[short][1], axes[short][0])
        else:                                                         # wide: straddle the wall at the edge nearest the robot
            edges = [box["center"] + sgn * box["half"][i] * axes[i] for i in (0, 1) for sgn in (1, -1)]
            normals = [sgn * axes[i] for i in (0, 1) for sgn in (1, -1)]
            k = int(np.argmin([np.linalg.norm(e - ROBOT_BASE) for e in edges]))
            (cx, cy), n = edges[k], normals[k]
            angle = np.arctan2(n[1], n[0])                            # fingertip line across the wall
        depth = min(0.02, 0.5 * (top - bottom))
        R = self._R_fingers(angle)
        self._to_safe(R, OPEN)
        self._servo_eef([cx, cy, CARRY_EEF_Z], R, OPEN, tol=0.02)
        self._servo_eef([cx, cy, top + 0.05], R, OPEN, tol=0.01)
        self._servo_eef([cx, cy, top - depth], R, OPEN, tol=0.005, vmax=0.25)
        for _ in range(12):
            self._step([0, 0, 0, 0, 0, 0, CLOSE])
        if self.env.held_object != name:
            self._servo_eef([cx, cy, top + 0.08], R, OPEN, tol=0.02)
            return False
        eef = self.env.eef_pos()
        # remember where the hand is on the object, so place() can put the object's centre on the spot
        self.held = {"name": name, "above_bottom": eef[2] - bottom, "offset": eef[:2] - box["center"], "box": box}
        self._servo_eef([cx, cy, CARRY_EEF_Z], R, CLOSE, tol=0.02)
        return True

    def place(self, spots, in_area=False):
        """Park the held object at the first spot it fits (turning it 90 deg in the hand if needed). Returns the spot or None.
        in_area: the spots may lie in the search area (putting an object back where it was)."""
        h = self.held
        choice = self.park_choice(spots, h["box"], h["name"], in_area=in_area)
        if choice is None:
            return None
        spot, turn = choice
        c, s = np.cos(turn), np.sin(turn)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        R = Rz @ self._R_now()
        x, y = np.asarray(spot) + Rz[:2, :2] @ h["offset"]
        self._servo_eef([x, y, CARRY_EEF_Z], R, CLOSE, tol=0.02)
        self._servo_eef([x, y, TABLE_Z + 0.012 + h["above_bottom"]], R, CLOSE, tol=0.006, vmax=0.25)
        for _ in range(8):
            self._step([0, 0, 0, 0, 0, 0, OPEN])
        self.held = None
        self._servo_eef([x, y, CARRY_EEF_Z], R, OPEN, tol=0.02)
        return spot

    def park_choice(self, spots, box, name, margin=0.02, in_area=False):
        """(spot, turn) for the first spot where `box`, centred there and turned by 0 or +-90 deg, lies on the
        table, outside the search area and clear of every other object. None if nothing fits."""
        others = [b for n, b in self.env.get_collision_scene().items() if n != name]
        for spot in spots:
            for turn in (0.0, np.pi / 2, -np.pi / 2):
                r = {"center": np.asarray(spot, float), "yaw": box["yaw"] + turn, "half": box["half"]}
                cs = _corners(r)
                on_table = np.all(np.abs(cs[:, 0]) <= TABLE_HALF[0]) and np.all(np.abs(cs[:, 1]) <= TABLE_HALF[1])
                if on_table and (in_area or not _overlap(r, AREA_BOX, 0.0)) and not any(_overlap(r, b, margin) for b in others):
                    return tuple(spot), turn
        return None

    # ------------------------------------------------------------ servoing

    def _servo(self, cam_goal, R_goal, grip, steps=150, tol=0.012, ang_tol=np.deg2rad(5), vmax=0.5):
        best, stall = np.inf, 0
        for _ in range(steps):
            T = self.env.wrist_pose()
            dp = np.asarray(cam_goal) - T[:3, 3]
            aa = quat2axisangle(mat2quat(R_goal @ T[:3, :3].T))
            err = np.linalg.norm(dp) + 0.05 * np.linalg.norm(aa)        # 1 rad counts as 5 cm
            if np.linalg.norm(dp) < tol and np.linalg.norm(aa) < ang_tol:
                return True
            stall = stall + 1 if err > best - 0.001 else 0             # blocked (e.g. fingers on an object)
            best = min(best, err)
            if stall > 15:
                return False
            self._step(np.r_[np.clip(dp / 0.05, -vmax, vmax), np.clip(aa / 0.5, -0.5, 0.5), grip])
            if self.stopped:
                return False
        return False

    def _servo_eef(self, eef_goal, R, grip, **kw):
        return self._servo(np.asarray(eef_goal) - R @ self.eef_in_cam, R, grip, **kw)

    def _step(self, action):
        state = self.env.step(action)
        self.n_steps += 1
        if self.on_step(state) and self.interruptible:
            self.stopped = True

    def _to_safe(self, R, grip):
        T = self.env.wrist_pose()
        if T[2, 3] < SAFE_CAM_Z - 0.03:
            self._servo([T[0, 3], T[1, 3], SAFE_CAM_Z], R, grip, tol=0.02)

    # ------------------------------------------------------------ geometry

    def _route(self, cam_goal, R):
        """[goal] if the straight path is clear, else up / across / down."""
        start = self.env.wrist_pose()[:3, 3]
        pts = [start + s * (cam_goal - start) for s in np.linspace(0, 1, 15)]
        if not any(self._hits(p, R) for p in pts):
            return [cam_goal]
        return [np.r_[start[:2], SAFE_CAM_Z], np.r_[cam_goal[:2], SAFE_CAM_Z], cam_goal]

    def _hits(self, cam_pos, R):
        """Camera, hand (3 points from the camera down to the tip) or the carried object's bottom
        corners inside an inflated box of the collision scene."""
        cam_pos = np.asarray(cam_pos)
        tip = cam_pos + R @ self.eef_in_cam
        probe = [cam_pos + f * (tip - cam_pos) for f in (0.0, 0.5, 1.0)]
        held = self.held["name"] if self.held else None
        if self.held:                                                 # carried object's footprint corners at its bottom
            h = self.held
            c, s = np.cos(h["box"]["yaw"]), np.sin(h["box"]["yaw"])
            centre = tip[:2] - h["offset"]
            bottom = tip[2] - h["above_bottom"]
            for sx in (1, -1):
                for sy in (1, -1):
                    d = np.array([sx * h["box"]["half"][0], sy * h["box"]["half"][1]])
                    probe.append(np.r_[centre + np.array([[c, -s], [s, c]]) @ d, bottom])
        for name, b in self.env.get_collision_scene().items():
            if name == held:
                continue
            c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
            for p in probe:
                d = p[:2] - b["center"]
                lx, ly = abs(d[0] * c + d[1] * s), abs(-d[0] * s + d[1] * c)
                if lx < b["half"][0] + INFLATE and ly < b["half"][1] + INFLATE and \
                        b["z"][0] - INFLATE < p[2] < b["z"][1] + INFLATE:
                    return True
        return False

    def _close_to(self, cam_goal, R, tol=0.02):
        T = self.env.wrist_pose()
        return np.linalg.norm(T[:3, 3] - cam_goal) < tol

    def _R_fingers(self, angle):
        """Straight-down camera rotation with the fingertip line along `angle` (world, in the table plane)."""
        f = self.R_down @ self.finger_in_cam
        d = (angle - np.arctan2(f[1], f[0]) + np.pi / 2) % np.pi - np.pi / 2   # fingers are symmetric: turn <= 90 deg
        c, s = np.cos(d), np.sin(d)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ self.R_down

    def _R_now(self):
        return self.env.wrist_pose()[:3, :3]


def _corners(b):
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    signs = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]])
    return np.asarray(b["center"]) + (signs * b["half"]) @ np.array([[c, s], [-s, c]])


def _overlap(a, b, gap):
    """Separating-axis test for two oriented footprints, with `gap` of required free space."""
    ca, cb = _corners(a), _corners(b)
    for r in (a, b):
        for ang in (r["yaw"], r["yaw"] + np.pi / 2):
            ax = np.array([np.cos(ang), np.sin(ang)])
            pa, pb = ca @ ax, cb @ ax
            if pa.max() + gap <= pb.min() or pb.max() + gap <= pa.min():
                return False
    return True


def look_at_R(cam, target, ref=None):
    """Camera rotation (OpenCV: x right, y down, z forward) looking from cam at target.

    ref None: image upright. ref given (a rotation): the roll closest to ref, i.e. ref's x axis
    projected onto the image plane. Keeping the roll near the start pose stops a camera that
    faces back toward the robot from rolling the wrist half a turn into its joint limits."""
    z = (np.asarray(target) - cam) / np.linalg.norm(np.asarray(target) - cam)
    if ref is not None:
        x = ref[:, 0] - (ref[:, 0] @ z) * z
        if np.linalg.norm(x) > 1e-3:
            x /= np.linalg.norm(x)
            return np.stack([x, np.cross(z, x), z], 1)
    up = np.array([0, 0, 1.0]) if abs(z[2]) < 0.99 else np.array([1.0, 0, 0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def _edge_dist(p, b):
    """Distance (m) from a point to an object's oriented footprint (0 inside)."""
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    d = np.asarray(p) - b["center"]
    lx, ly = d[0] * c + d[1] * s, -d[0] * s + d[1] * c
    return float(np.hypot(max(abs(lx) - b["half"][0], 0), max(abs(ly) - b["half"][1], 0)))

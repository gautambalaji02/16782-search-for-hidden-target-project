"""LIBERO kitchen-table scene for hidden-target search: environment and sensor interface.

    env = make_env(seed=0, wrist_res=(256, 256))
    rgb, depth, K, T_world_cam = env.get_wrist_rgbd()
    env.step([dx, dy, dz, droll, dpitch, dyaw, gripper])   # LIBERO's OSC delta-pose action
    env.reset(seed=1)

Everything here is what a planner may use: robot state and camera images.
Object poses, the target and the hider are in ground_truth.py (scoring and logging only).

Robot: LIBERO's mounted Franka Panda with OSC_POSE control (actions in [-1, 1];
1 = 5 cm / 0.5 rad per step at 20 Hz; last entry -1 opens, +1 closes the gripper).
"""
import os
import tempfile

os.environ.setdefault("MUJOCO_GL", "egl")        # headless rendering; must be set before robosuite loads

import mujoco
import numpy as np
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix, get_real_depth_map

from libero.libero.envs import OffScreenRenderEnv

from libero_env import config as C
from libero_env import objects  # noqa: F401  (registers `fork` and `search_cover` with LIBERO)
from libero_env import scene

_SEG_KEY = "segmentation_instance"


def make_env(seed, wrist_res=C.WRIST_RES, side_res=C.SIDE_RES, segmentation=True):
    """Build the scene and reset it to the layout for `seed`.

    wrist_res, side_res: (height, width) in pixels.
    segmentation: render instance masks (needed by observe() and ground_truth.target_pixels).
    """
    env = SearchEnv(wrist_res, side_res, segmentation)
    env.reset(seed)
    return env


class SearchEnv:
    def __init__(self, wrist_res, side_res, segmentation):
        self.wrist_res, self.side_res = tuple(wrist_res), tuple(side_res)
        self._segmentation = segmentation
        self._env = None
        self._built_for = None                    # target category the LIBERO scene was built with
        self.seed = None
        self._layout = None                       # scene.Layout of the last reset (ground truth)
        self._footprints = None                   # name -> scene.Footprint, measured at the last reset
        self._held = None                         # (name, T_grip_obj) while an object is attached
        self._scene_version, self._obs_cache = 0, None    # cached camera images (see _observe)
        self._viewer = None                       # live window (config.LIVE_VIEW)

    def _build(self):
        """(Re)build the LIBERO scene for the current target (C.TARGET): the target is one of its objects."""
        if self._env is not None:
            self._env.close()
        bddl = os.path.join(tempfile.mkdtemp(prefix="libero_search_"), "search_scene.bddl")
        scene.write_bddl(bddl)
        self._env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_names=[C.SIDE_CAMERA, C.WRIST_CAMERA],
            camera_heights=[self.side_res[0], self.wrist_res[0]],
            camera_widths=[self.side_res[1], self.wrist_res[1]],
            camera_depths=[False, True],
            camera_segmentations="instance" if self._segmentation else None,
            ignore_done=True,                     # no episode step limit (LIBERO's default horizon ends long runs)
        )
        self._built_for = C.TARGET

    # ------------------------------------------------------------ public interface

    def reset(self, seed):
        """New layout from `seed`: same seed -> same scene (and the same target). Returns robot state (see step)."""
        self.seed = seed
        self._held = None
        C.TARGET = scene.target_for(seed)
        if self._built_for != C.TARGET:
            self._build()
        np.random.seed(seed)                      # LIBERO's own placement and robot init noise
        self._env.reset()
        self._scene_version += 1
        self._set_cameras(False)                  # reset may rebuild the observables; render only in _observe()
        sim = self._env.sim
        rng = np.random.default_rng(seed)

        names = list(scene.obstacles()) + [scene.target_id()]
        base_quat = {n: self._body_quat(n) for n in names}
        pre = {n: self._pre_rotation(n) for n in names}                  # upside down / lying flat / as is
        fps = {n: self._footprint(n, R=pre[n]) for n in names}
        self._layout = scene.sample_layout(fps, rng)
        self._footprints = fps

        def place(name, xy, yaw):
            q_pre = np.zeros(4)
            mujoco.mju_mat2Quat(q_pre, pre[name].flatten())
            q = _qmul(q_pre, base_quat[name])
            q = _qmul([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], q)   # then yaw about world z
            base = C.STACK_ON.get(name)                                  # stacked: rests on top of `base`
            floor = C.TABLE_Z + (fps[base].z_high - fps[base].z_low if base else 0.0)
            z = floor - fps[name].z_low + 0.002
            self._set_free_joint(name, [xy[0], xy[1], z], q)

        for name, (xy, yaw) in self._layout.poses.items():
            place(name, xy, yaw)
        sim.forward()

        if C.PLACEMENT == "semantic":                 # the target must not be visible from the start pose
            tid, visible = scene.target_id(), {}
            for _ in range(C.START_HIDDEN_TRIES):
                if not self._target_detectable():
                    break
                key = (self._layout.relation, self._layout.hider)
                visible[key] = visible.get(key, 0) + 1
                new = scene.place_target_semantic(self._layout, fps, rng, exclude={k for k, n in visible.items() if n >= 3})
                if new is None:
                    break
                self._layout = new
                place(tid, *new.poses[tid])
                sim.forward()

        state = None
        for _ in range(C.SETTLE_STEPS):
            state = self.step(C.IDLE_ACTION)
        if C.GRASP_MODE == "suction":
            self._suction_look()
        if C.WRIST_FOVY is not None:                                      # narrower wrist view (LIBERO rebuilds
            m = self._m()[0]                                              # the model on reset, so set it each time)
            m.cam_fovy[m.camera(C.WRIST_CAMERA).id] = C.WRIST_FOVY
        self._scene_version += 1                  # camera / look changed after any render during reset
        return state

    def _live_sync(self):
        """Show the sim in a MuJoCo viewer window (opened on first use, reopened if the scene was rebuilt)."""
        sim = self._env.env.sim
        m, d = sim.model._model, sim.data._data
        if self._viewer is None or self._viewer_model is not m or not self._viewer.is_running():
            import mujoco.viewer
            if self._viewer is not None:
                self._viewer.close()
            self._viewer = mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False)
            self._viewer_model = m
        self._viewer.sync()

    def step(self, action):
        """Apply one 7-D action. Returns robot state only (joint, end-effector and gripper observations).

        In suction mode the last entry switches suction (> 0 on, <= 0 off); the fingers stay closed.
        """
        physical = list(action)
        if C.GRASP_MODE == "suction":
            physical[-1] = 1.0                    # fingers always closed: they form the suction tool's tip
        obs, _, _, _ = self._env.step(physical)
        self._scene_version += 1
        self._update_grasp(action[-1])
        if C.LIVE_VIEW:
            self._live_sync()
        state = {k: v for k, v in obs.items()
                 if k.startswith("robot0_") and not k.endswith(("_image", "_depth", _SEG_KEY))}
        state["grasped"] = self._held is not None
        return state

    # ------------------------------------------------------------ simulated grasp (suction or two-finger)

    def _update_grasp(self, grip_cmd):
        """While the gripper command is "close", attach an object in contact; release it on "open".

        config.GRASP_MODE:
          "suction"     any fingertip touching the object is enough (like a suction cup)
          "two_finger"  both fingers must touch it
        A friction grasp on these objects is unreliable in simulation (e.g. the upside-down
        bowl is a 5.6 g shell wider than the 8 cm gripper), so while held, the object is
        rigidly fixed to the gripper: after every step it is put back at its grasp-time pose
        relative to the grip site.
        """
        if grip_cmd <= 0:
            self._held = None
        elif self._held is None:
            name = self._object_in_fingers(both=C.GRASP_MODE == "two_finger")
            if name is not None:
                T_grip = self._grip_pose()
                self._held = (name, np.linalg.inv(T_grip) @ self._body_pose(name))
        if self._held is not None:
            name, T_rel = self._held
            T = self._grip_pose() @ T_rel
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, T[:3, :3].flatten())
            self._set_free_joint(name, T[:3, 3], quat)
            self._env.sim.forward()

    def _suction_look(self):
        """Draw the gripper as a suction tool: the two finger meshes become a stem and a cup.

        Display only: the hidden fingertip collision boxes (always closed) still make the
        contacts. Re-applied after every reset because LIBERO rebuilds the model.
        """
        m, d = self._m()
        site, hand = d.site("gripper0_grip_site").xpos, d.body("gripper0_right_gripper").xpos
        axis = (site - hand) / np.linalg.norm(site - hand)             # hand -> fingertips
        x = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0])
        x /= np.linalg.norm(x)
        R_world = np.stack([x, np.cross(axis, x), axis], 1)             # cylinder z along the tool
        parts = {"gripper0_leftfinger": (site - 0.035 * axis, [0.008, 0.032, 0], [0.55, 0.57, 0.6, 1]),    # stem
                 "gripper0_rightfinger": (site - 0.003 * axis, [0.022, 0.007, 0], [0.12, 0.12, 0.13, 1])}  # cup
        for g in range(m.ngeom):
            body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
            if body not in parts or m.geom_group[g] != 1:
                continue
            centre, size, rgba = parts[body]
            b = m.geom_bodyid[g]
            Rb = d.xmat[b].reshape(3, 3)
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, (Rb.T @ R_world).flatten())
            m.geom_type[g], m.geom_dataid[g] = mujoco.mjtGeom.mjGEOM_CYLINDER, -1
            m.geom_size[g], m.geom_pos[g], m.geom_quat[g] = size, Rb.T @ (centre - d.xpos[b]), q
            m.geom_rgba[g], m.geom_rbound[g], m.geom_matid[g] = rgba, 0.05, -1

    def _object_in_fingers(self, both):
        """Scene object in contact with both fingers (both=True) or with either one, or None."""
        m, d = self._m()
        objs = {self._body_id(n): n for n in list(scene.obstacles()) + [scene.target_id()]}
        touching = {"left": set(), "right": set()}
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            for finger, other in ((b1, b2), (b2, b1)):
                fname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, finger) or ""
                side = "left" if ("leftfinger" in fname or "joint1_tip" in fname) else \
                       "right" if ("rightfinger" in fname or "joint2_tip" in fname) else None
                while other not in objs and other != 0:
                    other = m.body_parentid[other]
                if side and other in objs:
                    touching[side].add(objs[other])
        hit = touching["left"] & touching["right"] if both else touching["left"] | touching["right"]
        return next(iter(hit)) if hit else None

    def _grip_pose(self):
        site = self._m()[1].site("gripper0_grip_site")
        return _pose(site.xpos, site.xmat.reshape(3, 3))

    def _body_pose(self, name):
        d = self._m()[1]
        b = self._body_id(name)
        return _pose(d.xpos[b], d.xmat[b].reshape(3, 3))

    @property
    def sense_range(self):
        """Distance (m) within which the wrist camera certifies the target's absence (None: unlimited). Sensor spec."""
        return C.SENSE_RANGE

    @property
    def held_object(self):
        """Name of the object attached to the gripper, or None."""
        return self._held[0] if self._held else None

    def get_wrist_rgbd(self):
        """Wrist (eye-in-hand) camera.

        Returns rgb (H, W, 3) uint8, depth (H, W) float32 in metres along the optical
        axis, K (3, 3) intrinsics, T_world_cam (4, 4) camera pose in the world.
        Images are upright (row 0 = top). Camera frame is OpenCV's: x right, y down,
        z forward, so a pixel (u, v) with depth d is at  T_world_cam @ [d * K^-1 (u, v, 1), 1].
        """
        obs = self._observe()
        cam = C.WRIST_CAMERA
        rgb = obs[f"{cam}_image"][::-1].copy()
        depth = get_real_depth_map(self._env.sim, obs[f"{cam}_depth"])[::-1, :, 0].astype(np.float32)
        K = get_camera_intrinsic_matrix(self._env.sim, cam, *self.wrist_res)
        T = get_camera_extrinsic_matrix(self._env.sim, cam)
        return rgb, depth, K, T

    def side_camera(self):
        """(K, T_world_cam) of the side camera (OpenCV axes), for drawing on side images."""
        return (get_camera_intrinsic_matrix(self._env.sim, C.SIDE_CAMERA, *self.side_res),
                get_camera_extrinsic_matrix(self._env.sim, C.SIDE_CAMERA))

    def get_side_rgb(self):
        """Side camera (LIBERO's agentview: from the far side of the table, facing the robot). (H, W, 3) uint8."""
        return self._observe()[f"{C.SIDE_CAMERA}_image"][::-1].copy()

    def wrist_pose(self):
        """T_world_cam of the wrist camera (OpenCV axes), without rendering. Robot state."""
        return get_camera_extrinsic_matrix(self._env.sim, C.WRIST_CAMERA)

    def eef_pos(self):
        """Grip site position (between the fingertips), world frame. Robot state."""
        return self._m()[1].site("gripper0_grip_site").xpos.copy()

    def fingertips(self):
        """World positions of the two fingertips (2, 3). Robot state."""
        d = self._m()[1]
        return np.stack([d.body("gripper0_finger_joint1_tip").xpos, d.body("gripper0_finger_joint2_tip").xpos])

    # ------------------------------------------------------------ perception oracle (planner-safe)

    def observe(self):
        """One wrist-camera observation with ORACLE perception in place of a detector.

        Returns {
          "rgb", "depth", "K", "T_world_cam":  as get_wrist_rgbd(),
          "detections": [{"id", "category", "box"}] for every object with >= DETECT_PX pixels
                        in the wrist image (box: see object_box). The target shows up here too
                        once enough of it is in view.
          "table_xy":   (N, 2) world xy of wrist depth pixels that hit bare table,
        }
        Only what the wrist camera sees is reported; occluded objects are not detected.
        Needs make_env(..., segmentation=True).
        """
        rgb, depth, K, T = self.get_wrist_rgbd()
        seg = self._observe()[f"{C.WRIST_CAMERA}_{_SEG_KEY}"][::-1, :, 0]
        names = list(self._env.env.model.instances_to_ids.keys())
        objs = set(scene.obstacles()) | {scene.target_id()}
        ids, counts = np.unique(seg, return_counts=True)
        dets = [{"id": names[i - 1], "category": self._category(names[i - 1]), "box": self.object_box(names[i - 1])}
                for i, n in zip(ids, counts) if i > 0 and names[i - 1] in objs and n >= C.DETECT_PX]
        tid = scene.target_id()
        dets = [d for d in dets if d["id"] != tid or self._in_range(d["box"], T)]

        v, u = np.nonzero(seg == 0)                                # pixels on no object: table, floor, walls
        z = depth[v, u]
        rays = np.linalg.inv(K) @ np.stack([u, v, np.ones_like(u)]).astype(float)
        P = (T[:3, :3] @ (rays * z) + T[:3, 3:4]).T
        table = np.abs(P[:, 2] - C.TABLE_Z) < C.TABLE_POINT_TOL
        if C.SENSE_RANGE is not None:
            table &= np.linalg.norm(P - T[:3, 3], axis=1) <= C.SENSE_RANGE
        return {"rgb": rgb, "depth": depth, "K": K, "T_world_cam": T, "detections": dets, "table_xy": P[table, :2]}

    def get_collision_scene(self):
        """Every obstacle's box (not the target), for MOTION PLANNING only. See object_box."""
        return {n: self.object_box(n) for n in scene.obstacles()}

    def target_spec(self):
        """What the search is for: category and footprint size (length, width, height in m). Part of the task."""
        return {"category": C.TARGET, **self._box_dims(scene.target_id())}

    def object_box(self, name):
        """Oriented bounding box of an object at its current pose, from its collision geometry.

        {"center": (x, y), "yaw": rad, "half": (hx, hy), "z": (bottom, top)}  (world frame)
        """
        P, origin = self._geom_points(name)
        R = self._m()[1].xmat[self._body_id(name)].reshape(3, 3)
        ax = R[:, 0] if abs(R[2, 0]) < 0.9 else R[:, 1]          # a horizontal body axis gives the yaw
        yaw = np.arctan2(ax[1], ax[0])
        c, s = np.cos(yaw), np.sin(yaw)
        local = P[:, :2] @ np.array([[c, -s], [s, c]])           # into the yaw-aligned frame
        lo, hi = local.min(0), local.max(0)
        mid = (lo + hi) / 2
        return {"center": origin[:2] + np.array([[c, -s], [s, c]]) @ mid, "yaw": float(yaw),
                "half": (hi - lo) / 2, "z": (float(origin[2] + P[:, 2].min()), float(origin[2] + P[:, 2].max()))}

    def _box_dims(self, name):
        b = self.object_box(name)
        return {"length": float(2 * max(b["half"])), "width": float(2 * min(b["half"])), "height": b["z"][1] - b["z"][0]}

    def _category(self, name):
        return dict(scene.obstacles()).get(name, (C.TARGET, None))[0]

    def close(self):
        self._env.close()

    # ------------------------------------------------------------ helpers

    def _observe(self):
        """Render the cameras now. Between calls they are switched off, so step() does physics only
        (LIBERO otherwise renders every camera on every step, ~4x slower). The images are cached until
        the scene changes (a step, a reset, an object moved by hand): observe(), get_wrist_rgbd() and
        get_side_rgb() at the same moment then share one render instead of rendering three times."""
        if self._obs_cache is not None and self._obs_cache[0] == self._scene_version:
            return self._obs_cache[1]
        self._set_cameras(True)
        try:
            obs = self._env.env._get_observations(force_update=True)
        finally:
            self._set_cameras(False)
        self._obs_cache = (self._scene_version, obs)
        return obs

    def _in_range(self, box, T_world_cam):
        """Is an object's box centre within config.SENSE_RANGE of the camera (always True if unset)?"""
        if C.SENSE_RANGE is None:
            return True
        c = np.r_[box["center"], (box["z"][0] + box["z"][1]) / 2]
        return np.linalg.norm(c - T_world_cam[:3, 3]) <= C.SENSE_RANGE

    def _target_detectable(self):
        """Would observe() report the target right now? (scene generation only)"""
        tid = scene.target_id()
        return self._wrist_pixels(tid) >= C.START_HIDDEN_PX and self._in_range(self.object_box(tid), self.wrist_pose())

    def _wrist_pixels(self, name):
        """Pixels of object `name` in the wrist camera's instance mask (scene generation only)."""
        seg = self._observe()[f"{C.WRIST_CAMERA}_{_SEG_KEY}"]
        ids = list(self._env.env.model.instances_to_ids.keys())
        return int(np.sum(seg == ids.index(name) + 1))

    def _set_cameras(self, on):
        inner = self._env.env
        for name in inner._observables:
            if name.startswith((C.WRIST_CAMERA, C.SIDE_CAMERA)):
                inner.modify_observable(name, "enabled", on)

    def _m(self):
        return self._env.sim.model._model, self._env.sim.data._data

    def _body_id(self, name):
        return self._env.sim.model.body_name2id(f"{name}_main")

    def _body_quat(self, name):
        return self._m()[1].xquat[self._body_id(name)].copy()

    def _set_free_joint(self, name, pos, quat):
        self._scene_version += 1                      # invalidates the cached camera images
        m, d = self._m()
        j = m.body_jntadr[self._body_id(name)]
        a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
        d.qpos[a:a + 3], d.qpos[a + 3:a + 7], d.qvel[v:v + 6] = pos, quat, 0.0

    def _pre_rotation(self, name):
        """World rotation applied to an object at reset before its yaw: upside down (config.FLIPPED),
        lying on its largest face (config.LAY_FLAT), or none."""
        if name in C.FLIPPED:
            return np.diag([1.0, -1.0, -1.0])                             # 180 deg about world x
        if name not in C.LAY_FLAT:
            return np.eye(3)
        P, _ = self._geom_points(name)
        Rb = self._m()[1].xmat[self._body_id(name)].reshape(3, 3)
        ext = np.ptp(P @ Rb, axis=0)                                      # size along each body axis
        v = Rb[:, int(np.argmin(ext))]                                    # thinnest direction, world frame
        v = v if v[2] >= 0 else -v
        axis = np.cross(v, [0, 0, 1.0])
        s, c = np.linalg.norm(axis), v[2]
        if s < 1e-9:
            return np.eye(3)
        k = axis / s
        Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        Q = np.eye(3) + s * Kx + (1 - c) * Kx @ Kx                        # Rodrigues: thinnest axis -> vertical
        xy = (P @ Q.T)[:, :2]                                             # then square it up with the world axes,
        areas = [np.prod(np.ptp(xy @ _rot2(a), axis=0)) for a in np.deg2rad(np.arange(90))]   # so the footprint is tight
        a = np.deg2rad(int(np.argmin(areas)))
        Rz = np.eye(3)
        Rz[:2, :2] = _rot2(a).T
        return Rz @ Q

    def _footprint(self, name, R=None):
        """scene.Footprint from the object's collision geometry at its reset pose, rotated by R (world) first."""
        P, _ = self._geom_points(name)
        if R is not None:
            P = P @ R.T
        lo, hi = P.min(0), P.max(0)
        return scene.Footprint(center=(lo[:2] + hi[:2]) / 2, half=(hi[:2] - lo[:2]) / 2, z_low=lo[2], z_high=hi[2])

    def _geom_points(self, name):
        """Collision-geometry points of an object, world frame minus the body origin; and the origin."""
        m, d = self._m()
        root = self._body_id(name)
        origin = d.xpos[root].copy()
        pts = []
        for g in range(m.ngeom):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue                                                  # visual only
            b = m.geom_bodyid[g]
            while b not in (0, root):
                b = m.body_parentid[b]
            if b != root:
                continue
            R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            if m.geom_type[g] == 7:                                       # mjGEOM_MESH
                mid = m.geom_dataid[g]
                local = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            else:                                                         # box / cylinder / sphere / capsule: bounding box
                s = m.geom_size[g]
                half = {6: s, 5: [s[0], s[0], s[1]], 2: [s[0]] * 3, 3: [s[0], s[0], s[1] + s[0]]}.get(m.geom_type[g], s)
                local = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
            pts.append(local @ R.T + p - origin)
        return np.concatenate(pts), origin


def _rot2(a):
    """2D rotation matrix; points (N, 2) @ _rot2(a) are rotated by -a."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _pose(p, R):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _qmul(a, b):
    """Hamilton product of (w, x, y, z) quaternions."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

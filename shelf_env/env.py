"""Shelf hidden-target scene in LIBERO: a parametric shelf, one object theme per level, a target
hidden under or behind objects (or in the open) with controllable probabilities.

    from shelf_env.env import make_env
    from shelf_env.params import ShelfParams
    env = make_env(seed=0, params=ShelfParams.preset("hard"))
    obs = env.observe()                     # oracle perception (as libero_env), plus free shelf surface
    env.step([0, 0, 0.5, 0, 0, 0, -1])      # OSC delta pose + suction (-1 off, +1 on)
    env.reset(seed=1)
    env.ground_truth()                      # scoring / logging only: where the target is and how it hides

Built on libero_env.search_env.SearchEnv (same robot, controller, cameras, simulated suction).
What changes: the scene (a shelf fixture instead of objects on the table), the layout, and the
"free surface" in observe() (shelf floors instead of bare table).

The LIBERO scene is built once per ShelfParams geometry and contains every catalog object and
every target; a seed places the ones it uses on the shelf and parks the rest on the floor behind
the side camera, invisible, non-colliding and gravity-compensated (they are excluded from
observe(), the collision scene and grasping).
"""
import os
import tempfile

os.environ.setdefault("MUJOCO_GL", "egl")

import json

import mujoco
import numpy as np

from libero.libero.envs import OffScreenRenderEnv
from libero_env.search_env import SearchEnv, _qmul
from shelf_env import config as C
from shelf_env import layout as L
from shelf_env.objects import register_shelf
from shelf_env.params import ShelfParams
from shelf_env.shelf import ShelfGeometry

SIZES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "object_sizes.json")
PARK_X, PARK_Y0, PARK_DY, PARK_Z = 3.0, -2.0, 0.3, 3.0   # unused objects: invisible, floating, far away (see _show)

BDDL = """(define (problem LIBERO_Kitchen_Tabletop_Manipulation)
  (:domain robosuite)
  (:language find the hidden object on the shelf)
    (:regions
      (drop_region (:target kitchen_table) (:ranges ((-3.0 -3.0 3.0 3.0))))
      (shelf_region (:target kitchen_table) (:ranges ((0.0 -0.01 0.01 0.0))))
    )
  (:fixtures
    kitchen_table - kitchen_table
    shelf_1 - {shelf}
  )
  (:objects
{objects}
  )
  (:obj_of_interest
    {first}
  )
  (:init
{init}
    (On shelf_1 kitchen_table_shelf_region)
  )
  (:goal (And (On {first} kitchen_table_drop_region)))
)
"""


def object_heights():
    """category -> height (m), measured by tools/measure_objects.py (needed before the scene exists, for auto gaps)."""
    with open(SIZES) as f:
        return {k: v[2] for k, v in json.load(f).items()}


def shelf_geometry(params):
    """ShelfGeometry for the params: explicit gaps, or auto (tallest object of the level's theme + headroom)."""
    if params.gaps is not None:
        gaps = tuple(params.gaps)
    else:
        h = object_heights()
        gaps = tuple(round(max(params.min_gap, max(h[c] for c in C.CATALOG[t]) + params.headroom), 3)
                     for t in params.themes)
    return ShelfGeometry(gaps=gaps, depth=params.depth, width=params.width, board=params.board, plinth=params.plinth)


def make_env(seed, params=None, wrist_res=C.WRIST_RES, side_res=C.SIDE_RES, segmentation=True):
    env = ShelfEnv(params or ShelfParams(), wrist_res, side_res, segmentation)
    env.reset(seed)
    return env


class ShelfEnv(SearchEnv):
    def __init__(self, params, wrist_res=C.WRIST_RES, side_res=C.SIDE_RES, segmentation=True):
        super().__init__(wrist_res, side_res, segmentation)
        self.params = params
        self.geom = shelf_geometry(params)
        from shelf_env.reach import ZONE_PROBES
        self.all_objects = [L.instance(c) for t in params.themes for c in C.CATALOG[t]]
        self.all_targets = [L.instance(t) for t in params.targets]
        self._probes = [L.instance(c) for c in ZONE_PROBES.values()
                        if L.instance(c) not in self.all_objects + self.all_targets]   # parked unless mapping zones
        self.zones = None
        self.feasible = None                              # {(target, level, mode)} that can be generated (see feasibility)
        self.active = []                                  # objects on the shelf this episode (not the target)
        self.target = None
        self._fps = None
        self._reach = None
        self.checks = {}                                  # results of the last reset's checks

    # ------------------------------------------------------------ build / reset

    def _build(self):
        if self._env is not None:
            self._env.close()
        shelf_cat = register_shelf(self.geom)
        names = list(dict.fromkeys(self.all_objects + self.all_targets + self._probes))
        by_cat = {}
        for n in names:
            by_cat.setdefault(n.rsplit("_", 1)[0], []).append(n)
        text = BDDL.format(shelf=shelf_cat, first=names[0],
                           objects="\n".join(f"    {' '.join(v)} - {k}" for k, v in by_cat.items()),
                           init="\n".join(f"    (On {n} kitchen_table_drop_region)" for n in names))
        path = os.path.join(tempfile.mkdtemp(prefix="libero_shelf_"), "shelf_scene.bddl")
        with open(path, "w") as f:
            f.write(text)
        self._env = OffScreenRenderEnv(
            bddl_file_name=path, camera_names=[C.SIDE_CAMERA, C.WRIST_CAMERA],
            camera_heights=[self.side_res[0], self.wrist_res[0]], camera_widths=[self.side_res[1], self.wrist_res[1]],
            camera_depths=[False, True], camera_segmentations="instance" if self._segmentation else None,
            ignore_done=True)
        self._built_for = self.geom

    def reset(self, seed, max_layouts=C.MAX_LAYOUTS):
        """New scene from `seed` (same seed + params -> same scene). Returns robot state (see step)."""
        self.seed, self._held = seed, None
        if self._built_for != self.geom:
            self._build()
            self._fps = None
        np.random.seed(seed)
        self._env.reset()
        self._place_shelf()
        self._go_home()
        names = self.all_objects + self.all_targets + self._probes
        self._pre = {n: self._pre_rot(n) for n in names}
        if self._fps is None:                             # once per build: footprints in a canonical orientation
            self._quat0, self._fps = self._canonical(names)
        if self.params.reach_zones and self.zones is None:
            self.zones = self._load_zones()
        if self.feasible is None:
            self.feasible = self._load_feasibility()
        rng = np.random.default_rng(seed)
        self._reach.rng = np.random.default_rng([seed, 1])   # IK seeds too: same seed -> same scene, whatever ran before
        choice = L.draw_choice(self.params, self.geom, self._fps, rng, self.feasible)   # fixed for the seed
        self.rejections = {}                              # why layout draws were rejected (diagnostics)
        for attempt in range(max_layouts):
            lay = L.sample_layout(self.params, self.geom, self._fps, rng, self.zones, choice)
            if lay is None:
                self.rejections["did_not_fit"] = self.rejections.get("did_not_fit", 0) + 1
                continue
            self._apply(lay)
            ok, checks = self._check(lay)
            if ok:
                self._layout, self.checks = lay, {**checks, "layout_attempts": attempt + 1, "rejections": dict(self.rejections)}
                break
            why = checks["reject"]
            self.rejections[why] = self.rejections.get(why, 0) + 1
        else:
            raise RuntimeError(f"seed {seed}: no layout hiding {choice[0]} ({choice[2]}, level {choice[1]}) passed the checks "
                               f"in {max_layouts} tries; rejections "
                               f"{self.rejections} (fewer objects, more headroom or a higher behind_max_visible)")
        state = None
        for _ in range(C.SETTLE_STEPS):
            state = self.step(C.IDLE_ACTION)
        self._suction_look()
        return state

    def _load_zones(self):
        """Reachable zones for this shelf (reach.zone_maps), cached in assets/_generated/ (takes ~1 min to compute)."""
        from shelf_env import reach
        from shelf_env.shelf import GEN_DIR
        key = json.dumps({"shelf": self.geom.key(), "x": self.params.front_x, "y": self.params.center_y,
                          "grid": reach.ZONE_GRID, "pitches": C.REACH_PITCHES, "probes": reach.ZONE_PROBES,
                          "tall": reach.TALL, "v": 1}, sort_keys=True)
        import hashlib
        path = os.path.join(GEN_DIR, f"zones_{hashlib.sha1(key.encode()).hexdigest()[:12]}.json")
        if os.path.exists(path):
            with open(path) as f:
                return reach.Zones.from_json(json.load(f))
        zones = reach.Zones(reach.zone_maps(self))
        os.makedirs(GEN_DIR, exist_ok=True)
        with open(path, "w") as f:
            json.dump(zones.to_json(), f)
        return zones

    FEAS_TRIES = 25

    def _load_feasibility(self):
        """Which (target, level, mode) combinations this shelf can actually produce, cached per geometry.

        "open" always can. For "under" and "behind", up to FEAS_TRIES layouts are drawn with that
        choice and checked (visibility; reachability is covered by the zones); a combination that
        never passes is infeasible (e.g. a 12.6 cm pen behind a 5 cm bottle is seen around from the
        side). Drawing the target's level and mode among the feasible ones keeps the requested
        probabilities exact over them; the infeasible ones are listed by feasibility_report()."""
        from shelf_env.shelf import GEN_DIR
        import hashlib
        key = json.dumps({"shelf": self.geom.key(), "params": {k: v for k, v in self.params.to_dict().items()
                                                               if k not in ("level_weights", "check_reach", "cover_pickable")},
                          "tries": self.FEAS_TRIES, "v": 1}, sort_keys=True, default=str)
        path = os.path.join(GEN_DIR, f"feasible_{hashlib.sha1(key.encode()).hexdigest()[:12]}.json")
        if os.path.exists(path):
            with open(path) as f:
                return {tuple(x) for x in json.load(f)}
        rng = np.random.default_rng(12345)
        feasible = set()
        for target in self.all_targets:
            for k in range(self.geom.n_levels):
                feasible.add((target, k, "open"))
                for mode in ("under", "behind"):
                    pairs = L.feasible_pairs(self.params, self.geom, self._fps, target)
                    if (k, mode) not in pairs:
                        continue
                    for _ in range(self.FEAS_TRIES):
                        lay = L.sample_layout(self.params, self.geom, self._fps, rng, self.zones, (target, k, mode, pairs))
                        if lay is None:
                            continue
                        self._apply(lay)
                        ok, _ = self._check(lay, reach=False)
                        if ok:
                            feasible.add((target, k, mode))
                            break
        os.makedirs(GEN_DIR, exist_ok=True)
        with open(path, "w") as f:
            json.dump(sorted(feasible), f)
        return feasible

    def feasibility_report(self):
        """{target: {level: [feasible modes]}} and the (target, level, mode) that the params ask for but cannot be made."""
        asked = {(t, k, m) for t in self.all_targets for k in range(self.geom.n_levels)
                 for m, w in self.params.p_hide.items() if w > 0}
        return sorted(self.feasible), sorted(asked - self.feasible)

    def _place_shelf(self):
        m = self._m()[0]
        b = self._env.sim.model.body_name2id("shelf_1_main")
        m.body_pos[b] = [self.params.front_x + self.geom.depth / 2, self.params.center_y, C.TABLE_Z + self.geom.height / 2]
        m.body_quat[b] = [1, 0, 0, 0]

    def _canonical(self, names):
        """Reference orientation (the model's default, qpos0) and footprint of every object in it.

        Not the orientation after LIBERO's reset: LIBERO turns its own objects by a random yaw that
        depends on the seed, so measuring there would make layouts depend on which seed ran first."""
        m, d = self._m()
        quat0 = {}
        for n in names:
            a = m.jnt_qposadr[m.body_jntadr[self._body_id(n)]]
            quat0[n] = m.qpos0[a + 3:a + 7].copy()
            self._set_free_joint(n, d.qpos[a:a + 3].copy(), quat0[n])
        self._env.sim.forward()
        return quat0, {n: self._footprint(n, R=self._pre[n]) for n in names}

    def _go_home(self):
        """Arm to the shelf start pose (reach.Reach.home: tool in front of the middle level, pointing in).
        LIBERO's own start pose puts the hand where the shelf stands."""
        from shelf_env.reach import JOINTS, Reach
        if self._reach is None:
            self._reach = Reach(self)
        self._reach.sync()
        q = self._reach.q_home if self._reach.q_home is not None else self._reach.home()
        if q is None:
            raise RuntimeError("no collision-free start pose in front of the shelf: move the shelf (front_x)")
        m, d = self._m()
        for j, v in zip(JOINTS, q):
            d.qpos[m.joint(j).qposadr[0]] = v
            d.qvel[m.joint(j).dofadr[0]] = 0.0
        self._env.sim.forward()
        # The OSC controller caches the end-effector state and its goal; without this the next
        # steps drive the arm back to LIBERO's start pose. Home also becomes its null-space posture.
        ctrl = self._env.env.robots[0].controller
        ctrl.update_initial_joints(np.array(q))
        ctrl.update(force=True)
        ctrl.reset_goal()

    def _apply(self, lay):
        """Put every placed object (and the target) on its level, park the rest."""
        self.target = lay.target
        self.active = [n for lvl in lay.levels for n in lvl]
        placed = set(lay.placements)
        park = [n for n in self.all_objects + self.all_targets + self._probes if n not in placed]
        for name, p in lay.placements.items():
            floor = C.TABLE_Z + self.geom.floor_z(p.level)
            self._pose(name, [p.xy[0], p.xy[1], floor - self._fps[name].z_low + 0.002], p.yaw)
        for name in placed:
            self._show(name, True)
        for i, name in enumerate(park):
            self._show(name, False)
            self._pose(name, [PARK_X, PARK_Y0 + i * PARK_DY, PARK_Z], 0.0)
        self._env.sim.forward()

    def _show(self, name, on):
        """Parked objects are invisible, collide with nothing and float (gravity compensated)."""
        m = self._m()[0]
        root = self._body_id(name)
        if not hasattr(self, "_geom_orig"):
            self._geom_orig = {}
        if name not in self._geom_orig:
            gs = [g for g in range(m.ngeom) if self._root_of(m.geom_bodyid[g]) == root]
            self._geom_orig[name] = (gs, m.geom_rgba[gs].copy(), m.geom_contype[gs].copy(), m.geom_conaffinity[gs].copy())
        gs, rgba, ct, ca = self._geom_orig[name]
        if on:
            m.geom_rgba[gs], m.geom_contype[gs], m.geom_conaffinity[gs] = rgba, ct, ca
        else:
            m.geom_rgba[gs, 3] = 0.0
            m.geom_contype[gs], m.geom_conaffinity[gs] = 0, 0
        bodies = [b for b in range(m.nbody) if self._root_of(b) == root]
        m.body_gravcomp[bodies] = 0.0 if on else 1.0

    def _root_of(self, b):
        m = self._m()[0]
        while m.body_parentid[b] != 0:
            b = m.body_parentid[b]
        return b

    def _pose(self, name, pos, yaw):
        q_pre = np.zeros(4)
        mujoco.mju_mat2Quat(q_pre, self._pre[name].flatten())
        q = _qmul([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], _qmul(q_pre, self._quat0[name]))
        self._set_free_joint(name, pos, q)

    def _pre_rot(self, name):
        cat = name.rsplit("_", 1)[0]
        spec = next((C.CATALOG[t][cat] for t in C.CATALOG if cat in C.CATALOG[t]), {})
        return np.diag([1.0, -1.0, -1.0]) if spec.get("flip") else np.eye(3)

    def _check(self, lay, reach=True):
        """Simulation checks of a layout: a "behind" target is hidden enough; everything is reachable."""
        from shelf_env import visibility
        checks = {"front_visible_frac": visibility.front_visible_fraction(self, lay)}
        if lay.mode == "behind":
            frac, straight = checks["front_visible_frac"], visibility.straight_ahead_visible(self, lay)
            checks["straight_ahead_visible"] = straight
            if straight or frac > self.params.behind_max_visible:
                return False, {**checks, "reject": "behind_too_visible"}
        if reach and self.params.check_reach:
            from shelf_env.reach import Reach
            if self._reach is None:
                self._reach = Reach(self)
            self._reach.sync()
            unreachable = self._reach.unreachable(lay)
            checks["unreachable"] = unreachable
            if unreachable:
                return False, {**checks, "reject": "unreachable:" + ",".join(sorted(n.rsplit("_", 1)[0] for n in unreachable))}
            if self.params.cover_pickable and lay.cover and self._reach.reachable(lay.cover, (lay.target,)) is None:
                return False, {**checks, "reject": "cover_not_pickable"}
            checks["target_direct_reachable"] = self._reach.direct_reachable(lay)
        return True, checks

    # ------------------------------------------------------------ planner interface (overrides)

    def observe(self):
        """As SearchEnv.observe(), but the free surface is the shelf floors: "surface_xyz" (N, 3) and
        "surface_level" (N,) for wrist depth pixels that hit a bare shelf floor."""
        rgb, depth, K, T = self.get_wrist_rgbd()
        seg = self._observe()[f"{C.WRIST_CAMERA}_segmentation_instance"][::-1, :, 0]
        names = list(self._env.env.model.instances_to_ids.keys())
        objs = set(self.active) | {self.target}
        ids, counts = np.unique(seg, return_counts=True)
        dets = [{"id": names[i - 1], "category": names[i - 1].rsplit("_", 1)[0], "box": self.object_box(names[i - 1])}
                for i, n in zip(ids, counts) if i > 0 and names[i - 1] in objs and n >= C.DETECT_PX]
        shelf_id = names.index("shelf_1") + 1 if "shelf_1" in names else -1
        v, u = np.nonzero((seg == 0) | (seg == shelf_id))
        z = depth[v, u]
        rays = np.linalg.inv(K) @ np.stack([u, v, np.ones_like(u)]).astype(float)
        P = (T[:3, :3] @ (rays * z) + T[:3, 3:4]).T
        floors = np.array([C.TABLE_Z + self.geom.floor_z(k) for k in range(self.geom.n_levels)])
        dz = np.abs(P[:, 2:3] - floors[None])
        level = np.argmin(dz, 1)
        x0 = self.params.front_x
        y0, y1 = self.params.center_y - self.geom.width / 2, self.params.center_y + self.geom.width / 2
        inside = (P[:, 0] >= x0) & (P[:, 0] <= x0 + self.geom.depth) & (P[:, 1] >= y0) & (P[:, 1] <= y1)
        keep = inside & (dz.min(1) < C.SURFACE_TOL)
        return {"rgb": rgb, "depth": depth, "K": K, "T_world_cam": T, "detections": dets,
                "surface_xyz": P[keep], "surface_level": level[keep]}

    def get_collision_scene(self):
        """Boxes of every object on the shelf (not the target) and of the shelf's boards and panels."""
        return {**{n: self.object_box(n) for n in self.active}, **self.shelf_boxes()}

    def shelf_boxes(self):
        """The shelf's boards and panels as world boxes {"center", "yaw", "half", "z"} (same format as object_box)."""
        g, fx, cy = self.geom, self.params.front_x, self.params.center_y
        t, D, W = g.board, g.depth, g.width
        out = {}
        for k in range(g.n_levels + 1):
            z1 = C.TABLE_Z + g.floor_z(k)
            out[f"shelf_board{k}"] = dict(center=np.array([fx + D / 2 + t / 2, cy]), yaw=0.0,
                                          half=np.array([D / 2 + t / 2, W / 2]), z=(z1 - t, z1))
        top = C.TABLE_Z + g.height
        for side, sy in (("left", 1), ("right", -1)):
            out[f"shelf_side_{side}"] = dict(center=np.array([fx + D / 2 + t / 2, cy + sy * (W / 2 + t / 2)]), yaw=0.0,
                                             half=np.array([D / 2 + t / 2, t / 2]), z=(C.TABLE_Z, top))
        out["shelf_back"] = dict(center=np.array([fx + D + t / 2, cy]), yaw=0.0, half=np.array([t / 2, W / 2 + t]),
                                 z=(C.TABLE_Z, top))
        return out

    def target_spec(self):
        return {"category": self.target.rsplit("_", 1)[0], **self._box_dims(self.target)}

    def ground_truth(self):
        """Scoring and logging only: target, level, theme, how it hides, the checks."""
        lay = self._layout
        return {"seed": self.seed, "target": lay.target, "level": lay.target_level,
                "theme": self.params.themes[lay.target_level], "mode": lay.mode, "cover": lay.cover,
                "levels": lay.levels, "gaps": list(self.geom.gaps), "p_pairs": {f"{k}/{m}": p for (k, m), p in lay.p_pairs.items()},
                **{k: v for k, v in self.checks.items()}}

    def _category(self, name):
        return name.rsplit("_", 1)[0]

    def _object_in_fingers(self, both):
        """Scene object on the shelf (or the target) touched by the fingertips (see SearchEnv)."""
        m, d = self._m()
        objs = {self._body_id(n): n for n in self.active + [self.target]}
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

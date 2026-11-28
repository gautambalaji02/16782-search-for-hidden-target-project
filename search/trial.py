"""One search trial: build a scene, run the hierarchical search, return a TrialResult.

This is the loop that used to live in run_search.main(), unchanged in behaviour:
  1. View planner -> execute (observing at SENSE_HZ) -> update the coverage map -> replan.
  2. When the view planner is stuck, the task planner lifts the best cover; back to 1.
It stops when the target is detected, no POSSIBLE cells remain, nothing is left to
lift, the plan limit or the sim-time budget is reached, or a UI asks to quit.

run_search.py wraps it with a viewer, the live map and video recording (hooks below);
the evaluation pipeline (search/eval) runs it headless in worker processes.

Hooks (all optional, set as attributes before run()):
  on_observe(trial, data, obs) -> bool   called after every observation; True = quit
  should_stop() -> bool                  polled between actions (e.g. viewer closed)
  on_plan(plan) / on_task(option|None)   the current view plan / cover move (for drawing)
  log(str)                               progress messages (default: silent)

Result metrics (TrialResult) - see the field comments. Times are SIM seconds unless
the name ends in _wall (wall-clock compute). `found` only counts a detection within
the time budget.
"""
import time
from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from search import config as C
from search.baselines import RandomViewPlanner
from search.coverage import CoverageGrid
from search.executor import Executor
from search.gain import ViewModel
from search.ig_rrt import InfoGainRRT, edge_time
from search.manipulation import Manipulator
from search.robot import Robot
from search.scene_gen import SceneParams, make_scene, reset
from search.sensing import Sensor
from search.task_planner import CoverTaskPlanner
from search.viewpoints import random_view

RANDOM_STUCK_AFTER = 3                  # random baseline: views in a row with no new cells -> stuck
ORACLE_VIEW_SAMPLES = 150               # view samples tried by the oracle estimate
TARGET_DISTURBED = 0.005                # m: target moved more than this -> the trial is suspect


def _is_grasp_contact(pair):
    """Gripper pad on a cover rod: the grasp itself, not a collision."""
    a, b = pair
    return ("_rod" in a and "pad" in b) or ("_rod" in b and "pad" in a)


def _is_pad_cover_contact(pair):
    """Gripper pad on another part of a cover (fingertips pressing on its top while grasping)."""
    a, b = pair
    return ("pad" in a and b.startswith("cover")) or ("pad" in b and a.startswith("cover"))

# End reasons (TrialResult.end_reason)
FOUND, TIME_BUDGET, PLAN_LIMIT = "found", "time_budget", "plan_limit"
NO_CELLS = "no_cells_left"              # every cell ruled out but the target was never detected (a bug)
STUCK_NO_LIFT = "stuck_lift_disabled"   # view planner stuck and lifting is off
STUCK_OCCLUDED = "stuck_occluded"       # view planner stuck, no cover left to lift
MANIP_FAILED = "manip_failed"           # view planner stuck, every cover move failed
QUIT, ERROR = "quit", "error"


@dataclass
class TrialConfig:
    seed: int = 3                       # scene seed
    scene: SceneParams = field(default_factory=SceneParams)
    planner: str = "ig"                 # "ig" | "random"
    planner_seed: int = None            # None: planner RNG seeded with `seed` (original run_search behaviour)
    lift: bool = True
    max_plans: int = 40                 # view plan/execute iterations
    time_budget: float = float("inf")   # s of sim time
    oracle: bool = False                # also compute oracle_time_est (costs ~1 s)
    stop_on_detect: bool = True         # False: keep searching after detection (measures pure coverage
                                        # efficiency, independent of where the target is)

    def to_dict(self):
        d = asdict(self)
        d["scene"] = self.scene.to_dict()
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["scene"] = SceneParams.from_dict(d.get("scene", {}))
        return cls(**d)


@dataclass
class TrialResult:
    config: dict
    # --- scene features
    workspace: str = ""
    region_area: float = 0.0            # m^2
    target_type: str = ""               # "open" | "covered"
    target_cover: str = None
    n_covers: int = 0
    n_obstacles: int = 0
    cells_start: int = 0                # POSSIBLE cells before any observation
    cells_after_first_view: int = 0     # ... after the start view (how hidden the scene is)
    # --- outcome
    found: bool = False                 # detected within the time budget
    found_at: float = None              # s sim
    end_reason: str = ""
    end_detail: str = ""
    sim_time: float = 0.0
    frac_ruled_out: float = 0.0         # of cells_start, at the end
    oracle_time_est: float = None       # s: straight-line time of an omniscient searcher (see oracle_time())
    # --- time breakdown
    view_sim_time: float = 0.0
    manip_sim_time: float = 0.0
    view_plan_wall: float = 0.0
    task_plan_wall: float = 0.0
    wall_time: float = 0.0
    # --- counts
    n_view_plans: int = 0
    n_lifts: int = 0
    n_lift_failures: int = 0
    wasted_lifts: int = 0               # successful lifts of a cover that did not hide the target, before detection
    first_lift_correct: bool = None     # covered targets with >= 1 lift: was the first lifted cover the right one
    lifts: list = field(default_factory=list)          # [cover, t_start, t_end, ok, est_time]
    # --- motion
    cam_path_len: float = 0.0           # m travelled by the camera (sampled at SENSE_HZ)
    joint_path_len: float = 0.0         # rad, sum over joints of |dq| (sampled at SENSE_HZ)
    # --- model accuracy (one entry per view plan)
    view_predicted: list = field(default_factory=list)  # cells the plan predicted to reveal
    view_gained: list = field(default_factory=list)     # cells actually ruled out while executing it
    # --- safety
    collisions: list = field(default_factory=list)      # invalid contact pairs seen during execution
                                                        # (gripper-pad/cover contacts excluded, see next)
    pad_cover_contacts: list = field(default_factory=list)  # fingertips touching a cover (not the rod) in a grasp
    target_disp: float = 0.0            # m the target moved (should be ~0)
    # --- time series: (sim time, POSSIBLE cells), recorded whenever the count changes
    series_t: list = field(default_factory=list)
    series_possible: list = field(default_factory=list)
    error: str = None

    def to_dict(self):
        return asdict(self)


class Trial:
    def __init__(self, cfg, want_rgb=False):
        self.cfg = cfg
        self.model, _, self.info = make_scene(cfg.seed, params=cfg.scene)
        model, info, ws = self.model, self.info, self.info.workspace
        self.world = mujoco.MjData(model)
        reset(model, self.world)
        pseed = cfg.seed if cfg.planner_seed is None else (cfg.seed, cfg.planner_seed)
        self.rng = np.random.default_rng(pseed)

        self.robot = Robot(model, ee_bounds=ws.ee_bounds)
        self.sensor = Sensor(model)
        self.grid = CoverageGrid(info.obstacles, info.covers, workspace=ws)   # the target is never given
        self.views = ViewModel(model, self.grid, info)
        if cfg.planner == "ig":
            self.planner = InfoGainRRT(self.robot, self.grid, self.views, self.rng)
        elif cfg.planner == "random":
            self.planner = RandomViewPlanner(self.robot, self.grid, self.rng)
        else:
            raise ValueError(f"unknown planner {cfg.planner!r}")
        self.ex = Executor(model, self.world, self.robot, viewer=None, realtime=False, frame_hz=C.SENSE_HZ)
        self.manip = Manipulator(model, self.world, self.robot, self.ex, self.rng)
        self.tasks = CoverTaskPlanner(self.grid, self.manip, info)
        self.want_rgb = want_rgb

        self.on_observe = None
        self.should_stop = None
        self.on_plan = None
        self.on_task = None
        self.log = lambda msg: None

        self.found_at = None
        self.n_plans = 0
        self.n_lifts = 0
        self.status = "start"

    @property
    def found(self):
        return self.found_at is not None

    def attach_viewer(self, viewer):
        """Show the motion in a passive MuJoCo viewer, in real time."""
        self.ex.viewer, self.ex.realtime = viewer, viewer is not None

    def close(self):
        self.sensor.close()

    # ------------------------------------------------------------ oracle

    def oracle_time(self, n_samples=ORACLE_VIEW_SAMPLES):
        """Time an omniscient searcher would need, by the planner's own models (an optimistic estimate).

        Open target:    straight-line time from the start pose to the closest valid view
                        that the visibility model says sees the target's cell.
        Covered target: best pick-and-place estimate for the target's cover (Manipulator),
                        then the same from the pre-place pose with that cover removed
                        from the occluders.
        Uses its own RNG, so the search itself is unaffected. None if no view was found.
        """
        rng, saved_rng = np.random.default_rng((self.cfg.seed, 99991)), self.manip.rng
        self.manip.rng = rng                                  # IK in best_pick_place must not use the search RNG
        try:
            return self._oracle_time(n_samples, rng)
        finally:                                              # leave the planner's state as it was
            self.manip.rng = saved_rng
            self.views.update_occluders(self.world)
            self.robot.allow()
            self.robot.sync(self.world)

    def _oracle_time(self, n_samples, rng):
        info, robot, views, grid = self.info, self.robot, self.views, self.grid
        robot.sync(self.world)
        q = robot.q_of(self.world)
        ij, _ = grid.cell_index(np.atleast_2d(info.target_xy))
        cell = np.array([ij[0, 0] * grid.ny + ij[0, 1]])
        views.update_occluders(self.world)
        t_task = 0.0
        if info.target_cover is not None:
            best = None
            for spot in self.tasks.free_spots(self.world):
                pp = self.manip.best_pick_place(info.target_cover, spot, q)
                if pp is not None and (best is None or pp.est_time < best.est_time):
                    best = pp
            if best is None:
                return None
            t_task, q = best.est_time, best.q_preplace
            k = [name for name, _ in views.obstacles + views.covers].index(info.target_cover)
            views.boxes = tuple(np.delete(a, k, 0) for a in views.boxes)
        pos, R = robot.cam_frame(q)
        if views.visible(pos, R, cell)[0]:
            return t_task
        best_t = None
        for _ in range(n_samples):
            qv = random_view(robot, q, rng, look_at=info.target_xy, workspace=info.workspace)
            if qv is None:
                continue
            t = edge_time(q, qv)
            if best_t is not None and t >= best_t:
                continue
            pos, R = robot.cam_frame(qv)
            if views.visible(pos, R, cell)[0] and robot.edge_valid(q, qv):
                best_t = t
        return None if best_t is None else t_task + best_t

    # ------------------------------------------------------------ search

    def run(self):
        cfg, info, grid, world, robot = self.cfg, self.info, self.grid, self.world, self.robot
        wall0 = time.perf_counter()
        res = TrialResult(config=cfg.to_dict(), workspace=info.workspace.name,
                          region_area=round(info.workspace.area, 4),
                          target_type="covered" if info.target_cover else "open",
                          target_cover=info.target_cover, n_covers=len(info.covers),
                          n_obstacles=len(info.obstacles), cells_start=grid.n_start)
        target_start = world.body("target").xpos.copy()
        if cfg.oracle:
            res.oracle_time_est = self.oracle_time()

        track = {"cam": None, "q": None, "last_possible": None}

        def observe(d):
            obs = self.sensor.observe(d, with_rgb=self.want_rgb)
            grid.update(obs.table_xy)
            if obs.detected and self.found_at is None:
                self.found_at = d.time
            q = robot.q_of(d)
            if track["cam"] is not None:
                res.cam_path_len += float(np.linalg.norm(obs.cam_pos - track["cam"]))
                res.joint_path_len += float(np.abs(q - track["q"]).sum())
            track["cam"], track["q"] = obs.cam_pos.copy(), q
            n = grid.n_possible
            if n != track["last_possible"] or obs.detected:
                res.series_t.append(round(float(d.time), 2))
                res.series_possible.append(n)
                track["last_possible"] = n
            quit_ = self.on_observe(self, d, obs) if self.on_observe else False
            return bool(quit_)

        def over_budget():
            return world.time >= cfg.time_budget

        def on_view_frame(d):                                 # view moves stop when the target is seen
            return observe(d) or (self.found and cfg.stop_on_detect) or over_budget()

        observe(world)                                        # observe from the start pose
        res.cells_after_first_view = grid.n_possible
        self.log(f"start: {grid.n_start} possible cells, {grid.n_possible} after the first view")

        reason, detail, no_gain = PLAN_LIMIT, "", 0
        while self.n_plans < cfg.max_plans:
            if self.found and cfg.stop_on_detect:
                reason = FOUND
                break
            if over_budget():
                reason = TIME_BUDGET
                break
            if grid.n_possible == 0:
                reason = NO_CELLS
                break
            if self.should_stop is not None and self.should_stop():
                reason = QUIT
                break

            robot.sync(world)
            self.views.update_occluders(world)
            plan = self.planner.plan(robot.q_of(world))
            res.view_plan_wall += plan.plan_time
            stuck = plan.stuck or (cfg.planner == "random" and no_gain >= RANDOM_STUCK_AFTER)

            if stuck:                                         # ---- task level: lift a cover
                if not cfg.lift:
                    reason, detail = STUCK_NO_LIFT, f"{grid.n_possible} possible cells left"
                    break
                t0 = time.perf_counter()
                options = self.tasks.options(world, robot.q_of(world))
                res.task_plan_wall += time.perf_counter() - t0
                if not options:
                    reason, detail = STUCK_OCCLUDED, f"{grid.n_possible} possible cells left"
                    break
                moved = False
                for opt in options:
                    self.status = opt.describe()
                    self.log(f"task: {opt.describe()}   ({len(options)} option(s))")
                    if self.on_plan:
                        self.on_plan(None)
                    if self.on_task:
                        self.on_task(opt)
                    before, t_sim = grid.n_possible, world.time
                    ok, msg = self.manip.execute(opt.pick_place, observe=observe, log=self.log)
                    res.manip_sim_time += world.time - t_sim
                    res.lifts.append([opt.cover, round(t_sim, 2), round(world.time, 2), ok,
                                      round(opt.pick_place.est_time, 2)])
                    if ok:
                        self.tasks.mark_moved(opt.cover)
                        self.n_lifts += 1
                        self.log(f"  done in {world.time - t_sim:.1f}s sim (estimated {opt.pick_place.est_time:.1f}s),"
                                 f" ruled out {before - grid.n_possible} on the way"
                                 + ("  TARGET DETECTED" if self.found else ""))
                        moved = True
                        break
                    res.n_lift_failures += 1
                    self.log(f"  failed: {msg}")
                if self.on_task:
                    self.on_task(None)
                self.status = ""
                no_gain = 0
                if not moved:
                    reason = MANIP_FAILED
                    break
                continue

            self.n_plans += 1                                 # ---- view level
            self.status = f"view plan: predicted {len(plan.predicted_cells)} new cells"
            if self.on_plan:
                self.on_plan(plan)
            before = grid.n_possible
            ex = self.ex.run(plan.path, on_frame=on_view_frame)
            res.view_sim_time += ex.sim_time
            gained = before - grid.n_possible
            res.view_predicted.append(int(len(plan.predicted_cells)))
            res.view_gained.append(int(gained))
            no_gain = 0 if gained > 0 else no_gain + 1
            self.log(f"plan {self.n_plans:2d}: {plan.n_nodes:3d} nodes {plan.plan_time:5.2f}s | branch "
                     f"{len(plan.path) - 1} edge(s) {ex.sim_time:4.1f}s | predicted {len(plan.predicted_cells):3d}"
                     f" cells, ruled out {gained:3d} | possible {grid.n_possible:3d}"
                     + ("  TARGET DETECTED" if self.found else ""))
        else:
            if self.found and cfg.stop_on_detect:             # detected during the last plan
                reason = FOUND

        # ---- metrics
        res.end_reason, res.end_detail = reason, detail
        res.sim_time = float(world.time)
        res.found = self.found and self.found_at <= cfg.time_budget
        res.found_at = None if self.found_at is None else round(float(self.found_at), 3)
        if self.found and not res.found:                      # detected, but too late
            res.end_reason = TIME_BUDGET
        res.frac_ruled_out = grid.fraction_ruled_out
        res.n_view_plans, res.n_lifts = self.n_plans, self.n_lifts
        ok_lifts = [lf for lf in res.lifts if lf[3]]
        res.wasted_lifts = sum(1 for lf in ok_lifts if lf[0] != info.target_cover
                               and (self.found_at is None or lf[1] < self.found_at))
        if info.target_cover is not None and ok_lifts:
            res.first_lift_correct = ok_lifts[0][0] == info.target_cover
        contacts = [c for c in self.ex.all_collisions if not _is_grasp_contact(c)]
        res.pad_cover_contacts = sorted(list(c) for c in contacts if _is_pad_cover_contact(c))
        res.collisions = sorted(list(c) for c in contacts if not _is_pad_cover_contact(c))
        res.target_disp = float(np.linalg.norm(world.body("target").xpos - target_start))
        res.wall_time = time.perf_counter() - wall0
        return res

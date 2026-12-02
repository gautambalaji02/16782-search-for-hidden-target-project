"""Greedy search for a hidden target in the LIBERO scene: look, or lift, whichever reveals most per second.

Each step the planner scores two kinds of action on its belief (belief.SearchMap):
  view  - sample N_VIEWS camera poses aimed at viable cells; predict the cells each would
          see (belief.ViewModel, seen objects as occluders);
  lift  - pick up a seen object that has not been moved and park it off the search area;
          its footprint cells become viewable.
  gain  = viable cells before - viable cells after (viable: the target still FITS there,
          see belief.py), so pockets too small for the target count for nothing.
  score = gain / estimated time (s). The best action is executed; the wrist camera keeps
          observing every OBS_EVERY steps, updating the map and the seen objects.
Stops when the target is detected, nothing viable is left, or the best gain < MIN_GAIN.

Knowledge: the task planner knows only what the wrist camera has shown it (oracle
detections) and the target's category and size. The motion level (motion.py) gets the
full collision scene for safety. Ground truth is not used by the planner.

Usage (from the repository root, in the `libero` conda env):
  python -m greedy_search.planner --seed 0           # -> greedy_search/out/seed000.mp4
"""
import argparse
import os
import time

import cv2
import numpy as np

from greedy_search.belief import AREA_X, AREA_Y, CELL, TABLE_Z, SearchMap, ViewModel
from greedy_search.motion import Motion, look_at_R
from libero_env import config as C
from libero_env.search_env import make_env

N_VIEWS = 40                        # view samples per decision
VIEW_DIST = (0.25, 0.35)            # m, camera to the looked-at point
VIEW_ELEV = (55, 85)                # deg above the table
VIEW_AZ = 60                        # deg either side of "towards the robot"
CAM_SPEED = 0.25                    # m/s, for time estimates
VIEW_FIXED_T = 1.0                  # s added to every view
LIFT_FIXED_T = 8.0                  # s added to every lift (descend, grasp, place, release)
RETURN_T = 12.0                     # s to put a parked object back where it stood (fixes, when every spot is taken)
MIN_GAIN = 3                        # cells
MAX_ACTIONS = 15
OBS_EVERY = 4                       # sim steps between observations while moving
ROBOT_BASE = np.array([-0.66, 0.0])
PLAN_BGR = (255, 60, 255)            # overlay colour for the next pose (magenta)
VIDEO_FPS = 10                       # one frame per OBS_EVERY steps (0.2 s of sim) -> 2x real time
FINAL_VIEWS = [(0.06, 0.18), (0.08, 0.22), (0.10, 0.26), (0.0, 0.30)]   # (m toward the robot, m above) the found target
PARK_SPOTS = [(-0.35, 0.50), (-0.22, 0.50), (-0.09, 0.50), (-0.35, -0.50), (-0.22, -0.50), (-0.09, -0.50)]

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


class GreedyPlanner:
    def __init__(self, env, rng, record=True, peek=False, retry=False, max_actions=MAX_ACTIONS):
        """peek:  after a lift, look at the uncovered spot before anything else (the carried object
                  blocks the wrist camera's view of its own footprint, so a plain lift often misses it).
           retry: a failed grasp may be tried once more instead of marking the object as done; and cells a
                  view promised but did not reveal are not counted again (no repeating a useless view).
        Both default to off, which is the original greedy behaviour."""
        self.env, self.rng, self.record = env, rng, record
        self.peek, self.retry, self.max_actions = peek, retry, max_actions
        self.found_at = None         # sim step at which the target was first detected
        self.map = self._make_map()
        obs = env.observe()
        self.vm = self._make_view_model(obs)
        self.stale = np.zeros_like(self.map.explored)   # retry fix: cells a view promised but did not reveal
        self.parked = []                                 # names of objects parked off the area, oldest first
        self.found = None
        self.frames, self.log = [], []
        self.status = "start"
        self.plan = None             # what the arm is about to do, for the video overlay
        self._last = obs
        self._absorb(obs)
        self.motion = self._make_motion()
        self.motion.home_before_grasp = retry
        self.motion.look_ref = self.motion.R_down if retry else None

    # ------------------------------------------------------------ scene hooks (shelf_search overrides these)

    def _make_map(self):
        return SearchMap(self.env.target_spec())

    def _make_view_model(self, obs):
        return ViewModel(self.map, obs["K"], obs["rgb"].shape[:2], max_range=getattr(self.env, "sense_range", None))

    def _make_motion(self):
        return Motion(self.env, self._on_step)

    # ------------------------------------------------------------ observing

    def _absorb(self, obs):
        _, found = self.map.update(obs)
        if found is not None and self.found is None:
            self.found = found
            self.found_at = getattr(getattr(self, "motion", None), "n_steps", 0)
        self._last = obs

    def _on_step(self, state):
        if self.motion.n_steps % OBS_EVERY == 0:
            self._absorb(self.env.observe())
            if self.record or C.LIVE_VIEW:
                frame = self._frame()
                if self.record:
                    self.frames.append(frame)
                if C.LIVE_VIEW:                          # live planner window (wrist | side | map + action text)
                    cv2.imshow("search planner", cv2.resize(frame, None, fx=1.4, fy=1.4))
                    cv2.waitKey(1)
        return self.found is not None

    # ------------------------------------------------------------ scoring

    def _fallback(self, options, viable):
        """The best gain is below MIN_GAIN: the action to take anyway, or None to stop. Greedy: stop."""
        return None

    def _value(self, mask):
        """Worth of a set of cells. Greedy: every viable cell counts 1. Subclasses weight cells."""
        return int(mask.sum())

    def _boxes(self, skip=()):
        return [o["box"] for n, o in self.map.objects.items() if n not in skip]

    def _view_options(self, viable, n_viable):
        cells = self.map.cell_xy(viable)
        cam_now = self.env.wrist_pose()[:3, 3]
        boxes = self._boxes()
        out = []
        for _ in range(N_VIEWS):
            look = np.r_[cells[self.rng.integers(len(cells))], TABLE_Z]
            toward = (ROBOT_BASE - look[:2]) / np.linalg.norm(ROBOT_BASE - look[:2])
            a = np.deg2rad(self.rng.uniform(-VIEW_AZ, VIEW_AZ))
            h = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ toward
            e, r = np.deg2rad(self.rng.uniform(*VIEW_ELEV)), self.rng.uniform(*VIEW_DIST)
            cam = look + r * np.r_[np.cos(e) * h, np.sin(e)]
            if np.linalg.norm(cam[:2] - ROBOT_BASE) > 0.75 or not self.motion.view_ok(cam, look):
                continue
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = look_at_R(cam, look, self.motion.look_ref), cam
            seen = self.vm.visible(T, boxes)
            if self.retry:
                seen &= ~self.stale
            gain = n_viable - self._value(self.map.viable(self.map.explored | seen))
            t = np.linalg.norm(cam - cam_now) / CAM_SPEED + VIEW_FIXED_T
            out.append({"kind": "view", "gain": gain, "time": t, "score": gain / t, "cam": cam, "look": look, "seen": seen})
        return out

    def _lift_options(self, n_viable):
        eef = self.env.eef_pos()
        out = []
        for name, o in self.map.objects.items():
            if o["moved"]:
                continue
            full = self.motion.park_choice(PARK_SPOTS, o["box"], name) is None
            if full and not (self.retry and self.parked):        # fixes: a parked object can be put back first
                continue
            fp = self.map.footprint(o["box"])
            gain = n_viable - self._value(self.map.viable(self.map.explored | fp))
            d = np.linalg.norm(o["box"]["center"] - eef[:2]) + 0.6          # there, then to a parking spot
            t = d / CAM_SPEED + LIFT_FIXED_T + (0.6 / CAM_SPEED + VIEW_FIXED_T if self.peek else 0.0) + (RETURN_T if full else 0.0)
            out.append({"kind": "lift", "gain": gain, "time": t, "score": gain / t, "object": name, "reveal": fp})
        return out

    # ------------------------------------------------------------ main loop

    def run(self):
        t0 = time.time()
        for k in range(self.max_actions):
            if self.found is not None:
                break
            viable = self.map.viable()
            if not viable.any():
                self.status = "nothing viable left"
                break
            n_viable = self._value(viable)
            options = self._view_options(viable, n_viable) + self._lift_options(n_viable)
            if not options:
                self.status = "no feasible action"
                break
            best = max(options, key=lambda o: o["score"])
            if best["gain"] < MIN_GAIN:
                best = self._fallback(options, viable)
            if best is None:
                self.status = f"best action reveals < {MIN_GAIN} viable cells"
                break
            entry = {"step": k, "kind": best["kind"], "gain": best["gain"], "time_est": round(best["time"], 1),
                     "viable_before": n_viable}
            n_views = sum(o["kind"] == "view" for o in options)
            why = f"+{best['gain']:.0f} viable cells in ~{best['time']:.1f}s = {best['score']:.0f} cells/s " \
                  f"(best of {n_views} views, {len(options) - n_views} lifts)"
            if best["kind"] == "view":
                self.status = f"#{k} VIEW: {why}"
                c, l = best["cam"], best["look"]
                self.plan = {"cam": c, "look": l,
                             "text": f"next camera pose ({c[0]:+.2f}, {c[1]:+.2f}, {c[2] - TABLE_Z:.2f} up), "
                                     f"looking at ({l[0]:+.2f}, {l[1]:+.2f})"}
                before = self.map.viable()
                entry["reached"] = self.motion.go_view(best["cam"], best["look"])
                if self.retry and self.found is None and (before & ~self.map.viable()).sum() < MIN_GAIN:
                    self.stale |= best["seen"]                         # it did not deliver: do not count these again
            else:
                name = best["object"]
                if self.motion.park_choice(PARK_SPOTS, self.map.objects[name]["box"], name) is None and self.parked:
                    entry["returned"] = self._return_parked()
                self.status = f"#{k} LIFT {name}: {why}"
                box = self.map.objects[name]["box"]
                park = self.motion.park_choice(PARK_SPOTS, box, name)
                g = box["center"]
                self.plan = {"cam": np.r_[g, box["z"][1] + 0.05], "look": np.r_[g, TABLE_Z], "park": park[0] if park else None,
                             "text": f"next: suction at ({g[0]:+.2f}, {g[1]:+.2f}), top {box['z'][1] - TABLE_Z:.2f} up"
                                     + (f"  ->  park at ({park[0][0]:+.2f}, {park[0][1]:+.2f})" if park else "")}
                self.motion.interruptible = False                      # a lift always finishes: pick, carry, set down
                ok = self.motion.pick(name)
                entry["object"], entry["grasped"] = name, ok
                if ok:
                    entry["parked_at"] = self.motion.place(PARK_SPOTS)
                    if entry["parked_at"] is not None:
                        self.parked.append(name)
                self.motion.interruptible = True
                tries = self.map.objects[name]["tries"] = self.map.objects[name].get("tries", 0) + 1
                self.map.objects[name]["moved"] = ok or not self.retry or tries >= 2
                if ok and self.peek and self.found is None:
                    entry["peeked"] = self._peek(box)
            entry["viable_after"] = int(self.map.viable().sum())
            self.log.append(entry)
            print("  " + "  ".join(f"{k}={v}" for k, v in entry.items()))
        if self.found is not None:
            self._finish()
        return {"found": self.found is not None, "status": self.status, "actions": len(self.log),
                "sim_steps": self.motion.n_steps, "sim_time_s": self.motion.n_steps * 0.05,
                "found_at_s": None if self.found_at is None else round(self.found_at * 0.05, 2),
                "wall_time_s": round(time.time() - t0, 1),
                "lifts": sum(e["kind"] == "lift" for e in self.log)}

    def _return_parked(self):
        """Every parking spot is taken: put the oldest parked object back where it stood (already searched)."""
        name = self.parked.pop(0)
        home = self.map.objects[name]["box0"]["center"]
        self.status = f"put {name} back to free a parking spot"
        self.plan = {"cam": None, "look": None, "park": tuple(home), "text": f"next: put {name} back where it stood"}
        self.motion.interruptible = False
        ok = self.motion.pick(name)
        spot = self.motion.place([tuple(home)], in_area=True) if ok else None
        self.motion.interruptible = True
        return name if spot is not None else None

    def _peek(self, box):
        """Look at where a lifted object stood: camera above that spot, looking down at it."""
        g = np.r_[box["center"], TABLE_Z]
        toward = (ROBOT_BASE - g[:2]) / np.linalg.norm(ROBOT_BASE - g[:2])
        for back, up in [(0.05, 0.28), (0.10, 0.30), (0.0, 0.34), (0.15, 0.32)]:
            cam = g + np.r_[back * toward, up]
            if self.motion.view_ok(cam, g):
                self.status = "peek at the uncovered spot"
                self.plan = {"cam": cam, "look": g, "text": f"next: look at the uncovered spot ({g[0]:+.2f}, {g[1]:+.2f})"}
                return self.motion.go_view(cam, g)
        return False

    def _finish(self):
        """Fixed ending once the target is seen: put down anything held, then bring the
        (empty) gripper close to the target, looking at it. The episode ends there."""
        m = self.motion
        m.stopped, m.interruptible = False, False
        t = np.r_[self.found["box"]["center"], TABLE_Z]
        if m.held is not None:
            self.status = f"FOUND {self.found['id']}: putting down {m.held['name']}"
            park = m.park_choice(PARK_SPOTS, m.held["box"], m.held["name"])
            self.plan = {"cam": None, "look": None, "park": park[0] if park else None,
                         "text": "next: park the held object" + (f" at ({park[0][0]:+.2f}, {park[0][1]:+.2f})" if park else "")}
            m.place(PARK_SPOTS)
        toward = (ROBOT_BASE - t[:2]) / np.linalg.norm(ROBOT_BASE - t[:2])
        self.status = f"FOUND {self.found['id']}: approaching with an empty gripper"
        for back, up in FINAL_VIEWS:                                   # closest collision-free pose first
            cam = t + np.r_[back * toward, up]
            if m.view_ok(cam, t):
                self.plan = {"cam": cam, "look": t,
                             "text": f"next camera pose ({cam[0]:+.2f}, {cam[1]:+.2f}, {up:.2f} up), "
                                     f"looking at the {self.found['category']}"}
                m.go_view(cam, t)
                break
        self.status = f"FOUND {self.found['id']}: done"
        self.plan = None

    # ------------------------------------------------------------ video

    def _frame(self):
        """wrist | side (with the next pose drawn in) | map, and a text band: chosen action, next pose."""
        wrist = self._last["rgb"][:, :, ::-1].copy()
        side = self._draw_plan_on_side(self.env.get_side_rgb()[:, :, ::-1].copy())
        img = np.hstack([wrist, side, self._map_image(wrist.shape[0])])
        for i, label in enumerate(["wrist camera", "side view (+ next pose)", "planner map (+ next pose)"]):
            cv2.putText(img, label, (i * wrist.shape[1] + 6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        band = np.zeros((44, img.shape[1], 3), np.uint8)
        cv2.putText(band, self.status, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        if self.plan:
            cv2.putText(band, self.plan["text"], (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.45, PLAN_BGR, 1)
        return np.vstack([img, band])

    def _draw_plan_on_side(self, img):
        """Project the next camera/grasp pose (and the point it looks at, or the parking spot) into the side view."""
        if not self.plan:
            return img
        K, T = self.env.side_camera()

        def px(p):
            pc = np.linalg.inv(T) @ np.r_[p, 1.0]
            if pc[2] <= 0:
                return None
            uv = K @ pc[:3] / pc[2]
            return int(uv[0]), int(uv[1])

        cam, look, park = self.plan.get("cam"), self.plan.get("look"), self.plan.get("park")
        a = px(cam) if cam is not None else None
        if a and look is not None and px(look):
            cv2.line(img, a, px(look), PLAN_BGR, 1, cv2.LINE_AA)
        if a:
            cv2.circle(img, a, 5, PLAN_BGR, 2, cv2.LINE_AA)
        if park is not None and px(np.r_[park, TABLE_Z]):
            p = px(np.r_[park, TABLE_Z])
            cv2.drawMarker(img, p, PLAN_BGR, cv2.MARKER_TILTED_CROSS, 10, 2)
            if a:
                cv2.line(img, a, p, PLAN_BGR, 1, cv2.LINE_AA)
        return img

    def _to_map(self, xy, size, width):
        return (int((AREA_Y[1] - xy[1]) / (AREA_Y[1] - AREA_Y[0]) * width),
                int((AREA_X[1] - xy[0]) / (AREA_X[1] - AREA_X[0]) * size))

    def _map_image(self, size):
        """Top view, robot at the bottom: explored = light, unexplored = dark, viable = orange, objects = blue."""
        img = np.full((self.map.nx, self.map.ny, 3), (60, 60, 60), np.uint8)
        img[self.map.explored] = (200, 215, 225)
        img[self.map.viable() & ~self.map.explored] = (40, 120, 230)
        for o in self.map.objects.values():
            img[self.map.footprint(o["box"]) & ~self.map.explored] = (170, 90, 40)
        img = img[::-1, ::-1]                                            # +x up, +y (robot's left) to the left
        img = cv2.resize(img, (int(size * self.map.ny / self.map.nx), size), interpolation=cv2.INTER_NEAREST)
        w = img.shape[1]
        if self.plan and self.plan.get("cam") is not None:                # next pose: ring + line to its look point
            a = self._to_map(self.plan["cam"][:2], size, w)
            if self.plan.get("look") is not None:
                cv2.line(img, a, self._to_map(self.plan["look"][:2], size, w), PLAN_BGR, 1, cv2.LINE_AA)
            cv2.circle(img, a, 6, PLAN_BGR, 2, cv2.LINE_AA)
        cv2.circle(img, self._to_map(self.env.wrist_pose()[:2, 3], size, w), 4, (0, 255, 255), -1)   # camera now
        if self.found is not None:
            cv2.circle(img, self._to_map(self.found["box"]["center"], size, w), 7, (0, 255, 0), 2)
        return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--suffix", default="", help="added to the video name, e.g. annotated -> seed001_spoon_annotated.mp4")
    ap.add_argument("--fixes", action="store_true", help="peek after each lift and retry a failed grasp once")
    args = ap.parse_args()

    env = make_env(args.seed)
    planner = GreedyPlanner(env, np.random.default_rng(args.seed), record=not args.no_video,
                            peek=args.fixes, retry=args.fixes)
    suffix = f"_{args.suffix}" if args.suffix else ""
    path = os.path.join(OUT, f"seed{args.seed:03d}_{env.target_spec()['category']}{suffix}.mp4")
    if not args.no_video:
        os.makedirs(OUT, exist_ok=True)
        planner.frames = _VideoStream(path)          # frames go straight to disk, not into memory
    print(f"seed {args.seed}: searching for a {env.target_spec()['category']} "
          f"({env.target_spec()['length'] * 100:.1f} x {env.target_spec()['width'] * 100:.1f} cm)", flush=True)
    try:
        result = planner.run()
    finally:
        if not args.no_video:
            for _ in range(2 * VIDEO_FPS):
                planner.frames.append(planner._frame())
            planner.frames.close()
            print(f"video: {path} ({planner.frames.n / VIDEO_FPS:.0f} s)", flush=True)

    from libero_env.ground_truth import get_ground_truth                 # scoring only, after the search
    result["true_hider"] = get_ground_truth(env)["hider_id"]
    print("result:", result)
    env.close()


class _VideoStream:
    """list-like .append() that writes each frame to an mp4 right away."""

    def __init__(self, path, fps=VIDEO_FPS):
        self.path, self.fps, self.vw, self.n = path, fps, None, 0

    def append(self, frame):
        if self.vw is None:
            h, w = frame.shape[:2]
            self.vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self.vw.write(frame)
        self.n += 1

    def close(self):
        if self.vw is not None:
            self.vw.release()


if __name__ == "__main__":
    main()

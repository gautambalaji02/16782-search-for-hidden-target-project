"""Live demo: greedy vs the trained association planner race to find a target you pick.

  python -m assoc_search.live_demo                      # then open http://127.0.0.1:8765
  python -m assoc_search.live_demo --memory assoc_search/out/demo_train/memory.json --port 8765

Pick a target on the page (fork, spoon, pen, eraser, or an everyday object: milk, cookies, ketchup,
plate, book, stapler). Both planners get the same new scene (seeds never used in training) and race:
the page shows each one's wrist camera | side view | planner map live, its sim time, and who found
the target first. Underneath, the learned association table, with the target highlighted, and the
weights the association planner starts this search with.

No new planning logic: the planners are built exactly as run.run_episode builds them ("greedy" and
"learn" with the memory's posterior-mean weights; peek and retry fixes on). For the everyday objects
the association planner has never searched for them: their weights come only from transfer through
the association graph learned in training.

How the race runs: one process, two simulations, one thread each. The planners take turns one sim
step at a time (a fair race in simulated time; when one finishes the other runs alone), and every
GPU call (step, render, observe, reset) goes through one lock, so the GPU load is that of a single
run. Apply the GPU power fix first (libero_env/README.md). The memory is not changed by the demo
unless --learn is given.
"""
import argparse
import json
import os
import random
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from libero_env import config as C
from assoc_search import run as R                      # semantic scenes, before any env is built
from assoc_search.memory import OTHER, AssociationMemory
from assoc_search.planner import WeightedPlanner
from assoc_search.viz_transfer import PRETTY, demo_scene_settings, shared_link_matrix, table_image
from greedy_search.planner import GreedyPlanner
from libero_env.search_env import make_env

HERE = os.path.dirname(os.path.abspath(__file__))
TARGETS = [("fork", "fork"), ("spoon", "spoon"), ("pen", "pen"), ("eraser", "eraser"), ("milk", "milk"),
           ("cookies", "cookies"), ("ketchup", "ketchup"), ("plate", "plate"), ("black_book", "book"),
           ("stapler", "stapler")]
VARIANTS = ("greedy", "learn")
GPU = threading.RLock()                                # every GPU call (step / render / observe / reset)
DISPLAY_EVERY = 2                                      # sim steps between live-view frames (per planner)
VIEW_PX = 256                                          # live-view camera image size


# ------------------------------------------------------------------ turn taking

class Turnstile:
    """The two planners step alternately; a finished planner no longer takes turns."""

    def __init__(self):
        self.cond = threading.Condition()
        self.turn, self.active = 0, [True, True]

    def reset(self):
        with self.cond:
            self.turn, self.active = 0, [True, True]
            self.cond.notify_all()

    def take(self, i):
        with self.cond:
            self.cond.wait_for(lambda: self.turn == i or not self.active[1 - i])

    def give(self, i):
        with self.cond:
            if self.active[1 - i]:
                self.turn = 1 - i
            self.cond.notify_all()

    def done(self, i):
        with self.cond:
            self.active[i] = False
            self.cond.notify_all()


IDLE_FRAME = np.full((VIEW_PX + 44, 3 * VIEW_PX, 3), 40, np.uint8)
cv2.putText(IDLE_FRAME, "waiting for a race...", (3 * VIEW_PX // 2 - 125, VIEW_PX // 2 + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)


class LatestFrame:
    """The newest live-view frame of one planner; the page's MJPEG stream waits on it."""

    def __init__(self):
        self.frame, self.n = None, 0
        self.cond = threading.Condition()

    def append(self, frame):
        with self.cond:
            self.frame, self.n = frame, self.n + 1
            self.cond.notify_all()

    def close(self):
        pass


# ------------------------------------------------------------------ one planner, one thread, one simulation

class Racer(threading.Thread):
    def __init__(self, i, variant, race):
        super().__init__(daemon=True)
        self.i, self.variant, self.race = i, variant, race
        self.env, self.planner, self.sink = None, None, LatestFrame()
        self.go = threading.Event()
        self.result, self.error, self.done = None, None, True
        self.racing = False                           # turn-taking only during the race, not while resetting

    def run(self):                                    # the env lives in this thread (its GL context too)
        while True:
            self.go.wait()
            self.go.clear()
            try:
                self._race()
            except Exception:
                self.error = traceback.format_exc()
                print(self.error, flush=True)
            finally:
                self.done = True
                self.race.turns.done(self.i)

    def _race(self):
        target, seed, memory = self.race.target, self.race.seed, self.race.memory
        with GPU:
            C.TARGET_MODE = target
            if self.env is None:
                self.env = make_env(seed)
                self._wrap(self.env)
            else:
                self.env.reset(seed)
            if self.i == 0:                           # scoring only, shown after the race: where it really is
                from libero_env.ground_truth import get_ground_truth
                gt = get_ground_truth(self.env)
                anchor = gt["objects"][gt["hider_id"]]["category"] if gt["hider_id"] else None
                self.race.truth = (f"{gt['relation']} the {PRETTY.get(anchor, anchor)}" if anchor
                                   else str(gt["relation"]))
        rng = np.random.default_rng(seed)             # same view samples for both, as in run.py
        kw = dict(record=False, peek=True, retry=True, max_actions=R.MAX_ACTIONS)   # live view: see _display
        if self.variant == "greedy":
            self.planner = GreedyPlanner(self.env, rng, **kw)
        else:
            self.planner = WeightedPlanner(self.env, rng, memory.weights(target), **kw)
        self._steps = 0
        with GPU:
            self.sink.append(self._display_frame())
        self.race.ready.wait()                        # both scenes built: start together
        self.racing = True
        try:
            self.result = self.planner.run()
        finally:
            self.racing = False
            with GPU:
                self.sink.append(self._display_frame())   # final state ("FOUND ...: done")
        if self.variant == "learn" and self.race.learn and self.planner.found is not None:
            for r, c, _, w in self.planner.relation_of_find():
                memory.add_find(target, r, c, credit=w, seed=seed)
            memory.save()

    def _wrap(self, env):
        """Route the env's GPU calls through the lock, and its steps through the turnstile."""
        step, observe, side, wrist = env.step, env.observe, env.get_side_rgb, env.get_wrist_rgbd
        turns, i = self.race.turns, self.i

        def stepped(action):
            if not self.racing:                       # reset's settling steps: no turns (avoids a deadlock)
                with GPU:
                    return step(action)
            turns.take(i)
            try:
                with GPU:
                    out = step(action)
                    self._steps += 1
                    if self._steps % DISPLAY_EVERY == 0:
                        self.sink.append(self._display_frame())
                    return out
            finally:
                turns.give(i)

        def locked(fn):
            def call(*a, **k):
                with GPU:
                    return fn(*a, **k)
            return call

        env.step, env.observe, env.get_side_rgb, env.get_wrist_rgbd = stepped, locked(observe), locked(side), locked(wrist)

    def _display_frame(self):
        """Live-view frame: wrist | side (+ next pose) | planner map, with the planner's action text.
        Two plain colour renders (no depth / segmentation), so it is cheap; the planner's own
        observations are unaffected."""
        p, sim = self.planner, self.env._env.sim
        wrist = sim.render(width=VIEW_PX, height=VIEW_PX, camera_name=C.WRIST_CAMERA)[::-1, :, ::-1].copy()
        side = sim.render(width=VIEW_PX, height=VIEW_PX, camera_name=C.SIDE_CAMERA)[::-1, :, ::-1].copy()
        img = np.hstack([wrist, p._draw_plan_on_side(side), p._map_image(VIEW_PX)])
        for k, label in enumerate(["wrist camera", "side view (+ next pose)", "planner map"]):
            cv2.putText(img, label, (k * VIEW_PX + 6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        band = np.zeros((44, img.shape[1], 3), np.uint8)
        cv2.putText(band, p.status, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        if p.plan:
            cv2.putText(band, p.plan["text"], (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 60, 255), 1)
        return np.vstack([img, band])

    def status(self):
        p = self.planner
        if p is None:
            return {"state": "loading", "sim_s": 0.0}
        steps = getattr(getattr(p, "motion", None), "n_steps", 0)
        found = p.found is not None
        return {"state": "done" if self.done else "searching",
                "sim_s": round(steps * 0.05, 1),
                "found": found,
                "found_at_s": round(p.found_at * 0.05, 1) if found and p.found_at is not None else None,
                "lifts": sum(e.get("kind") == "lift" for e in getattr(p, "log", [])),
                "actions": len(getattr(p, "log", [])),
                "status": getattr(p, "status", ""),
                "error": bool(self.error)}


class Race:
    def __init__(self, memory, learn):
        self.memory, self.learn = memory, learn
        self.turns, self.ready = Turnstile(), threading.Event()
        self.target, self.seed, self.started, self.truth = None, None, None, None
        self.racers = [Racer(i, v, self) for i, v in enumerate(VARIANTS)]
        for r in self.racers:
            r.start()
        self.table_cache = {}

    @property
    def busy(self):
        return any(not r.done for r in self.racers)

    def start(self, target, seed=None):
        if self.busy:
            return False
        self.target, self.seed, self.started = target, seed or random.randint(20000, 99999), time.time()
        self.turns.reset()
        self.ready.clear()
        for r in self.racers:
            r.planner, r.result, r.error, r.done = None, None, None, False
            r.sink.frame = None
            r.go.set()
        self.truth = None
        threading.Thread(target=self._release, daemon=True).start()
        return True

    def _release(self):                               # start both searches once both scenes are built
        while self.busy and any(r.planner is None for r in self.racers):
            time.sleep(0.1)
        self.ready.set()
        while self.busy:
            time.sleep(0.5)
        st = self.status()["planners"]
        print(f"RACE {self.target} seed {self.seed}: truly {self.truth} | " + " | ".join(
            f"{v} {'found at %.1f s' % s['found_at_s'] if s.get('found') else 'NOT found'} "
            f"({s.get('lifts')} lifts, {s.get('sim_s')} s)" for v, s in st.items()), flush=True)

    def status(self):
        st = {v: r.status() for v, r in zip(VARIANTS, self.racers)}
        winner = None
        if self.target and all(s.get("state") == "done" for s in st.values()):
            t = {v: s["found_at_s"] if s.get("found") else None for v, s in st.items()}
            if t["greedy"] is not None or t["learn"] is not None:
                winner = min((x for x in t.items() if x[1] is not None), key=lambda x: x[1])[0]
                if t["greedy"] is not None and t["learn"] is not None and abs(t["greedy"] - t["learn"]) < 0.25:
                    winner = "tie"
        w = self.memory.weights(self.target) if self.target else {}
        prior = sorted(w.items(), key=lambda kv: -kv[1])[:5]
        return {"target": self.target, "label": dict(TARGETS).get(self.target, self.target), "seed": self.seed,
                "busy": self.busy, "planners": st, "winner": winner,
                "truth": None if self.busy else self.truth,
                "prior": [["anywhere" if s == OTHER else f"{s[0]} {PRETTY.get(s[1], s[1])}", round(v, 2)]
                          for s, v in prior]}

    def table_png(self, target):
        if target not in self.table_cache:
            with GPU:                                 # matplotlib is not thread-safe either
                img = table_image(self.memory, 560, shared_link_matrix, highlight=target)
            self.table_cache[target] = cv2.imencode(".png", img)[1].tobytes()
        return self.table_cache[target]


# ------------------------------------------------------------------ web page

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Search Race</title>
<style>
 :root{--blue:#4272b0;--orange:#dd8452;--ink:#1d222b;--mute:#6b7280;--bg:#f4f5f7}
 body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
 header{text-align:center;padding:18px 16px 6px}
 h1{margin:0;font-size:34px} .sub{color:var(--mute);margin-top:4px}
 .targets{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;padding:12px 16px}
 .targets button{font-size:16px;padding:9px 16px;border-radius:8px;border:1px solid #cfd4dc;background:white;cursor:pointer}
 .targets button.kitchen{border-color:#e7b9a0} .targets button.study{border-color:#a9bfdc}
 .targets button:disabled{opacity:.45;cursor:default}
 .grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;padding:6px 16px}
 .panel{border:4px solid;border-radius:6px;background:white;overflow:hidden}
 .panel.greedy{border-color:var(--blue)} .panel.learn{border-color:var(--orange)}
 .head{color:white;padding:8px 14px} .greedy .head{background:var(--blue)} .learn .head{background:var(--orange)}
 .name{font-weight:700;font-size:22px} .state{font-size:18px;margin-top:2px;min-height:24px}
 .panel img{width:100%;display:block;background:#222;min-height:120px}
 #banner{text-align:center;font-size:26px;font-weight:700;min-height:36px;padding:6px}
 .bottom{display:grid;grid-template-columns:auto 320px;gap:24px;justify-content:center;padding:6px 16px 24px;align-items:start}
 .bottom img{max-width:100%;background:white;border-radius:6px}
 .prior{background:white;border-radius:6px;padding:12px 16px} .prior h3{margin:0 0 8px;font-size:16px}
 .prior td{padding:2px 8px 2px 0} .bar{height:10px;background:var(--orange);border-radius:3px}
 @media (max-width:900px){.grid,.bottom{grid-template-columns:1fr}}
</style></head><body>
<header><h1 id="title">Pick something to find</h1><div class="sub" id="sub">Greedy vs Object Association · same scene, live</div></header>
<div class="targets" id="targets"></div>
<div id="banner"></div>
<div class="grid">
 <div class="panel greedy"><div class="head"><div class="name">GREEDY</div><div class="state" id="s-greedy">waiting</div></div><img id="f-greedy" src="/stream/greedy" alt=""></div>
 <div class="panel learn"><div class="head"><div class="name">OBJECT ASSOCIATION</div><div class="state" id="s-learn">waiting</div></div><img id="f-learn" src="/stream/learn" alt=""></div>
</div>
<div class="bottom"><div><img id="table" alt=""><div class="sub" style="text-align:center">Learned object associations (red = none, green = strong)</div></div>
 <div class="prior"><h3 id="prior-h">Association planner's expectations</h3><table id="prior"></table></div></div>
<script>
const T = __TARGETS__, KITCHEN = ["fork","spoon","milk","cookies","ketchup","plate"];
const box = document.getElementById("targets");
for (const [k, label] of T) { const b = document.createElement("button"); b.textContent = label;
  b.className = KITCHEN.includes(k) ? "kitchen" : "study"; b.onclick = () => fetch("/start?target=" + k); box.appendChild(b); }
function fmt(s){ if(!s) return "waiting"; if(s.state==="loading") return "building the scene…";
  if(s.found) return "found in " + s.found_at_s.toFixed(1) + " s  (" + s.lifts + " lift" + (s.lifts==1?"":"s") + ")";
  if(s.state==="done") return "not found (" + s.sim_s.toFixed(1) + " s)";
  return "searching…  " + s.sim_s.toFixed(1) + " s"; }
let lastTarget = null;
async function tick(){
  try{
    const st = await (await fetch("/status")).json();
    for (const b of box.children) b.disabled = st.busy;
    if (st.target){
      document.getElementById("title").textContent = "Find the " + st.label.toUpperCase();
      for (const v of ["greedy","learn"]) document.getElementById("s-"+v).textContent = fmt(st.planners[v]);
      const w = st.winner, ban = document.getElementById("banner");
      ban.textContent = (!w ? (st.busy ? "" : "Neither found it") : w==="tie" ? "Tie" : (w==="learn" ? "Object Association" : "Greedy") + " found it first")
        + (st.truth && !st.busy ? "  (the " + st.label + " was " + st.truth + ")" : "");
      ban.style.color = w==="learn" ? "var(--orange)" : w==="greedy" ? "var(--blue)" : "var(--ink)";
      if (st.target !== lastTarget){ lastTarget = st.target;
        document.getElementById("table").src = "/table.png?target=" + st.target;
        document.getElementById("prior-h").textContent = "Association planner's expectations for the " + st.label;
        document.getElementById("prior").innerHTML = st.prior.map(([s,v]) =>
          `<tr><td>${s}</td><td style="width:120px"><div class="bar" style="width:${Math.round(v*120)}px"></div></td><td>${v.toFixed(2)}</td></tr>`).join(""); }
    }
  } catch(e) {}
  setTimeout(tick, 250);
}
tick();
</script></body></html>"""


def handler(race):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _stream(self, racer):
            """MJPEG: push every new live-view frame as soon as it exists."""
            if racer is None:
                return self._send(404, b"", "text/plain")
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            sink, last = racer.sink, -1
            try:
                while True:
                    with sink.cond:
                        sink.cond.wait_for(lambda: sink.n != last, timeout=2.0)
                        frame, last = sink.frame, sink.n
                    if frame is None:                         # no race yet: a placeholder, so the page finishes loading
                        frame = IDLE_FRAME
                    jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                    self.wfile.write(jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/":
                self._send(200, PAGE.replace("__TARGETS__", json.dumps(TARGETS)).encode(), "text/html; charset=utf-8")
            elif u.path == "/start":
                t = q.get("target", [""])[0]
                ok = t in dict(TARGETS) and race.start(t, int(q['seed'][0]) if q.get('seed', [''])[0].isdigit() else None)
                self._send(200 if ok else 409, json.dumps({"started": ok}).encode(), "application/json")
            elif u.path == "/status":
                self._send(200, json.dumps(race.status()).encode(), "application/json")
            elif u.path.startswith("/stream/"):
                self._stream(dict(zip(VARIANTS, race.racers)).get(u.path.split("/")[-1]))
            elif u.path.startswith("/frame/"):
                v = u.path.split("/")[-1].split(".")[0]
                r = dict(zip(VARIANTS, race.racers)).get(v)
                f = r.sink.frame if r else None
                if f is None:
                    self._send(204, b"", "image/jpeg")
                else:
                    self._send(200, cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(), "image/jpeg")
            elif u.path == "/table.png":
                t = q.get("target", [None])[0]
                self._send(200, race.table_png(t), "image/png")
            else:
                self._send(404, b"not found", "text/plain")
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", default=os.path.join(HERE, "out", "demo_train", "memory.json"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--learn", action="store_true", help="add the association planner's finds to the memory")
    args = ap.parse_args()
    demo_scene_settings()
    memory = AssociationMemory(args.memory)
    memory.path = args.memory
    race = Race(memory, args.learn)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(race))
    server.daemon_threads = True                      # open video streams do not block shutdown
    print(f"live demo: http://127.0.0.1:{args.port}   (memory: {args.memory}, {len(memory.finds)} finds)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

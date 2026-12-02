"""One video of learning and transfer: greedy vs the association planner, eraser then pen.

No new planning logic: this drives run.run_episode and AssociationMemory exactly as run.py does
(learner = "learn", posterior-mean weights), and only draws what happens.

Phase 1  target = eraser, --eraser episodes: the learner starts from an empty memory.
Phase 2  target = pen, --pen episodes: the learner keeps the eraser memory, so the pen's first
         searches use only what transfers through the association graph.

Video (--out/learning_and_transfer.mp4), per episode:
  top     greedy | association planner on the same scene (wrist | side | map each), with a header
  bottom  association table: object x object, red (none) -> green (strong), values in the cells.
          Cell (a, b) = affinity of a to b from the learner's finds, with the same formula the
          planner uses for transfer (memory.py): direct links plus BETA x two-hop links, each row
          normalised. Shown as it is during the search, then held 3 s after the episode's update.

Scene settings for this demo (in memory only; world_model.py is not edited):
  - eraser and pen placement tables: study objects only, about 65 % "under" (see demo_scene_settings)
  - "beside" / "behind" placements 0.5-1.5 cm from the anchor (instead of 1-3 cm)
  - 15 % of placements stay uniformly random (world_model.EPS)

Usage (repository root, libero env active, GPU power fix applied; see libero_env/README.md):
  python -m assoc_search.viz_transfer --eraser 1 --pen 0 --out assoc_search/out/viz_test
  python -m assoc_search.viz_transfer --eraser 20 --pen 5 --out assoc_search/out/viz_under
"""
import argparse
import json
import os

import cv2
import numpy as np

from libero_env import config as C
from assoc_search import run as R                      # switches libero_env to semantic scenes
from assoc_search.memory import AssociationMemory
from libero_env import world_model as W
from libero_env.search_env import make_env

HERE = os.path.dirname(os.path.abspath(__file__))
HOLD_S = 3                                             # seconds the updated table is held after an episode

# rows / columns of the table: category -> label (kitchen first, then study)
OBJECTS = [("akita_black_bowl", "bowl"), ("glazed_rim_porcelain_ramekin", "ramekin"), ("plate", "plate"),
           ("ketchup", "ketchup"), ("milk", "milk"), ("cookies", "cookies"), ("fork", "fork"), ("spoon", "spoon"),
           ("file_box", "file box"), ("pen_stand", "pen stand"), ("black_book", "book"), ("stapler", "stapler"),
           ("pen", "pen"), ("eraser", "eraser")]
PRETTY = dict(OBJECTS)


def demo_scene_settings():
    """Study-only placements, mostly "under" (where learned associations save the most time: greedy
    leaves lifts for last), tighter beside/behind gap. Keeps the 15 % uniform placements (W.EPS)."""
    W.TRUTH["eraser"] = [("under", "file_box", 0.35), ("under", "pen_stand", 0.30), ("beside", "pen", 0.15),
                         ("beside", "black_book", 0.10), ("beside", "stapler", 0.10)]
    W.TRUTH["pen"] = [("under", "file_box", 0.65), ("beside", "eraser", 0.15), ("beside", "pen_stand", 0.10),
                      ("beside", "black_book", 0.10)]          # the pen fits under the file box only
    # kitchen: under the bowl (the only kitchen hider they fit), or beside any kitchen item
    W.TRUTH["fork"] = [("under", "akita_black_bowl", 0.45), ("beside", "spoon", 0.15), ("beside", "plate", 0.10),
                       ("beside", "cookies", 0.10), ("beside", "milk", 0.10), ("beside", "ketchup", 0.10)]
    W.TRUTH["spoon"] = [("under", "akita_black_bowl", 0.45), ("beside", "fork", 0.15), ("beside", "plate", 0.10),
                        ("beside", "cookies", 0.10), ("beside", "milk", 0.10), ("beside", "ketchup", 0.10)]
    # everyday objects as targets (live demo): beside things of their own zone; no training needed
    kitchen, study = ["akita_black_bowl", "plate", "cookies", "milk", "ketchup", "fork", "spoon"], \
        ["file_box", "pen_stand", "black_book", "stapler", "pen", "eraser"]
    for target, zone in (("milk", kitchen), ("cookies", kitchen), ("ketchup", kitchen), ("plate", kitchen),
                         ("black_book", study), ("stapler", study)):
        W.TRUTH[target] = [("beside", a, 1.0) for a in zone if a != target]
    W.NEAR_GAP = (0.005, 0.015)


# ------------------------------------------------------------------ association table

def association_matrix(memory):
    """Row-normalised affinity between every pair of objects (memory.py's transfer formula, all pairs)."""
    cats = [c for c, _ in OBJECTS]
    idx = {c: i for i, c in enumerate(cats)}
    A = np.zeros((len(cats), len(cats)))
    for a, row in memory.graph().items():
        for b, v in row.items():
            if a in idx and b in idx:
                A[idx[a], idx[b]] = v
    s = A.sum(1, keepdims=True)
    Ah = np.divide(A, s, out=np.zeros_like(A), where=s > 0)
    M = Ah + memory.beta * Ah @ Ah                      # direct + two-hop
    np.fill_diagonal(M, 0)
    s = M.sum(1, keepdims=True)
    return np.divide(M, s, out=np.zeros_like(M), where=s > 0)


def shared_link_matrix(memory):
    """Association for display: two objects are associated when they are linked to the same things.

    Cosine similarity of the objects' link vectors in the association graph (memory.graph(), built only
    from the planner's finds), with each object also linked to itself (weight = its total links), so a
    direct link (milk - fork) counts as well as shared ones (milk and cookies both linked to the fork).
    Symmetric, 0..1. A view of the memory; the planner itself still uses memory.py's formulas."""
    cats = [c for c, _ in OBJECTS]
    idx = {c: i for i, c in enumerate(cats)}
    A = np.zeros((len(cats), len(cats)))
    for a, row in memory.graph().items():
        for b, v in row.items():
            if a in idx and b in idx:
                A[idx[a], idx[b]] = v
    B = A + np.diag(A.sum(1))
    norm = np.linalg.norm(B, axis=1, keepdims=True)
    U = np.divide(B, norm, out=np.zeros_like(B), where=norm > 0)
    M = U @ U.T
    np.fill_diagonal(M, 0)
    return M


def table_image(memory, size, matrix=association_matrix, highlight=None):
    """The association table as a BGR image, `size` px tall: names, values, red-to-green legend."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    M = matrix(memory)
    labels = [l for _, l in OBJECTS]
    fig, ax = plt.subplots(figsize=(size / 100 * 1.25, size / 100), dpi=100)
    shown = np.ma.masked_where(np.eye(len(M), dtype=bool), M)
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#dddddd")
    im = ax.imshow(shown, cmap=cmap, vmin=0, vmax=1)
    cats = [c for c, _ in OBJECTS]
    if highlight in cats:                                  # outline the target's row and column
        from matplotlib.patches import Rectangle
        k = cats.index(highlight)
        for xy, w, h in (((-0.5, k - 0.5), len(cats), 1), ((k - 0.5, -0.5), 1, len(cats))):
            ax.add_patch(Rectangle(xy, w, h, fill=False, ec="#111111", lw=2.2))
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(len(M)):
        for j in range(len(M)):
            if i != j:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("association", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3][:, :, ::-1].copy()
    plt.close(fig)
    return img


# ------------------------------------------------------------------ video

def read_frames(path):
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    os.remove(path)
    return out


class Combined:
    """One mp4: header, greedy | association side by side, association table underneath."""

    def __init__(self, path):
        self.path, self.vw, self.w = path, None, None

    def write(self, greedy, learn, table, header):
        gap = np.full((greedy.shape[0], 8, 3), 255, np.uint8)
        top = np.hstack([greedy, gap, learn])
        w = top.shape[1]
        band = np.zeros((38, w, 3), np.uint8)
        x = 8
        for txt, col in header:
            cv2.putText(band, txt, (x, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
            x += cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0][0] + 40
        canvas = np.full((table.shape[0], w, 3), 255, np.uint8)
        x0 = (w - table.shape[1]) // 2
        canvas[:, x0:x0 + table.shape[1]] = table
        frame = np.vstack([band, top, canvas])
        if self.vw is None:
            self.vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), R.VIDEO_FPS,
                                      (frame.shape[1], frame.shape[0]))
        self.vw.write(frame)

    def close(self):
        if self.vw is not None:
            self.vw.release()


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eraser", type=int, default=10, help="eraser episodes (learning)")
    ap.add_argument("--pen", type=int, default=5, help="pen episodes (transfer)")
    ap.add_argument("--seed0", type=int, default=5000)
    ap.add_argument("--out", default=os.path.join(HERE, "out", "viz_full"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    demo_scene_settings()

    memory = AssociationMemory()
    memory.path = os.path.join(args.out, "memory.json")
    video = Combined(os.path.join(args.out, "learning_and_transfer.mp4"))
    plan = ["eraser"] * args.eraser + ["pen"] * args.pen
    times = {"greedy": [], "learn": []}
    env = None
    for i, target in enumerate(plan):
        seed = args.seed0 + i
        C.TARGET_MODE = target
        if env is None:
            env = make_env(seed)
        table_before = table_image(memory, 520)
        recs, frames = {}, {}
        for variant in ("greedy", "learn"):
            env.reset(seed)
            raw = os.path.join(args.out, f"_raw_{variant}.mp4")
            rec, rel = R.run_episode(env, variant, seed, memory if variant == "learn" else None, mean=True, video=raw)
            frames[variant] = read_frames(raw)
            recs[variant] = rec
            t = rec["found_at_s"] if rec["found"] else rec["sim_time_s"]
            times[variant].append(t)
            if variant == "learn" and rel is not None:
                for r, c, _, w in rel:
                    memory.add_find(target, r, c, credit=w, seed=seed)
                memory.save()
            rec.update(episode=i + 1)
            with open(os.path.join(args.out, "episodes.jsonl"), "a") as f:
                f.write(json.dumps(rec, default=float) + "\n")
            print(f"episode {i + 1}/{len(plan)} ({target}) {variant:6s} {'found' if rec['found'] else 'NOT found'} "
                  f"at {t:.1f} s, {rec['lifts']} lifts; truly {rec['true_relation']} {rec['true_anchor']}; "
                  f"learner recorded {rec.get('found_as')}", flush=True)

        g, l = frames["greedy"], frames["learn"]
        n = max(len(g), len(l))
        g += [g[-1]] * (n - len(g))
        l += [l[-1]] * (n - len(l))

        def header(final):
            out = [(f"episode {i + 1}/{len(plan)}   find the {target.upper()}", (255, 255, 255))]
            for v, name, col in (("greedy", "GREEDY", (255, 200, 120)), ("learn", "ASSOCIATION", (90, 160, 255))):
                if final:
                    r = recs[v]
                    txt = f"{name}: {times[v][-1]:.1f} s ({'found' if r['found'] else 'not found'}, " \
                          f"{r['lifts']} lifts)   avg {np.mean(times[v]):.1f} s"
                else:
                    txt = f"{name}: searching"
                out.append((txt, col))
            return out

        for fg, fl in zip(g, l):
            video.write(fg, fl, table_before, header(final=False))
        table_after = table_image(memory, 520)
        for _ in range(HOLD_S * R.VIDEO_FPS):
            video.write(g[-1], l[-1], table_after, header(final=True))
        cv2.imwrite(os.path.join(args.out, f"table_after_ep{i + 1:02d}.png"), table_after)
    video.close()
    if env is not None:
        env.close()
    print(f"video: {video.path}")
    print(f"mean time to find: greedy {np.mean(times['greedy']):.1f} s, association {np.mean(times['learn']):.1f} s")


if __name__ == "__main__":
    main()

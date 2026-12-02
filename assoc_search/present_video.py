"""Presentation version of a viz_transfer.py video: 1920x1080, clear labels, searches fast-forwarded.

Re-renders <run>/learning_and_transfer.mp4 without re-simulating, using <run>/episodes.jsonl for
the per-episode results:
  - centred title "Find the ERASER" / "Find the PEN" with the phase and episode number
  - a coloured header per planner (GREEDY blue, OBJECT ASSOCIATION orange): episode number while
    searching, then time to find, lifts and running average; a matching border around each panel
  - the association table underneath with a one-line caption
  - each header switches to "found in X s" at the moment that planner finds the target (from its time
    to find); the episode continues until the slower one is done, then cuts straight to the result
  - search footage sped up so the whole video lasts --duration s; the result and updated table are
    shown for HOLD_S s after each episode

Episode boundaries are found in the source video: only during the 3 s hold after an episode does
its header show the long result line, which reaches the right part of the header band.

Usage:
  python -m assoc_search.present_video assoc_search/out/viz_under --duration 60
"""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

FPS = 10
HEAD_H = 76                         # px, planner header: name line + status line
HOLD_S = 1.0                        # s the result + updated table is shown after each episode
SOURCE_DT = 0.2                     # s of sim time per source frame (planner observes every 4 steps of 0.05 s)
W, H = 1920, 1080
BLUE, ORANGE, DARK, GREY = (66, 114, 176), (221, 132, 82), (24, 28, 36), (120, 126, 138)
FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")


def font(size, bold=False):
    return ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


F_TITLE, F_SUB, F_HEAD, F_BODY, F_CAP = font(46, True), font(24), font(28, True), font(22), font(22)

# source layout (viz_transfer.Combined): 38 px header | planner halves | table
SRC_HEADER, SRC_TOP, SRC_GAP = 38, 300, 8          # header, planner panels (256 + 44 px band), gap


def load_results(run):
    recs = {}
    for r in map(json.loads, open(os.path.join(run, "episodes.jsonl"))):
        recs[(r["episode"], r["variant"])] = r
    n = max(e for e, _ in recs)
    return recs, n


def ttf(r):
    return r["found_at_s"] if r["found"] else r["sim_time_s"]


def segment(path):
    """Yield (frame, is_hold) for the source video. is_hold marks an episode's end hold: only then does
    the source header show the long result line (times, averages), which reaches its right side."""
    cap = cv2.VideoCapture(path)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f, bool(f[4:SRC_HEADER - 4, 1300:].max() > 128)


def split_source(f):
    """Source frame -> (greedy panel, association panel, table area)."""
    top_h = SRC_TOP
    half_w = (f.shape[1] - SRC_GAP) // 2
    top = f[SRC_HEADER:SRC_HEADER + top_h]
    table = f[SRC_HEADER + top_h:]
    xs = np.where(table.min(axis=(0, 2)) < 245)[0]                        # crop the table's white margins
    table = table[:, xs[0]:xs[-1] + 1] if len(xs) else table
    return top[:, :half_w], top[:, half_w + SRC_GAP:], table


def compose(greedy, assoc, table, ep, n_eraser, n_total, recs, done):
    """done: {variant: True once that planner has found the target / given up}."""
    img = Image.new("RGB", (W, H), (245, 246, 248))
    d = ImageDraw.Draw(img)
    target = recs[(ep, "greedy")]["target"]
    phase = (f"Learning phase · episode {ep} of {n_eraser}" if target == "eraser"
             else f"Transfer phase (no pen searches before) · episode {ep - n_eraser} of {n_total - n_eraser}")
    title = f"Find the {target.upper()}"
    d.text((W // 2, 34), title, font=F_TITLE, fill=DARK, anchor="mm")
    d.text((W // 2, 78), phase, font=F_SUB, fill=GREY, anchor="mm")

    # planner panels
    pw = (W - 3 * 24) // 2
    scale = pw / greedy.shape[1]
    ph = int(greedy.shape[0] * scale)
    y0 = 110
    for k, (panel, variant, name, col) in enumerate(((greedy, "greedy", "GREEDY", BLUE),
                                                     (assoc, "learn", "OBJECT ASSOCIATION", ORANGE))):
        x = 24 + k * (pw + 24)
        d.rectangle([x - 4, y0 - 4, x + pw + 3, y0 + HEAD_H + ph + 3], fill=col)
        d.text((x + 14, y0 + 22), f"{name}", font=F_HEAD, fill="white", anchor="lm")
        r = recs[(ep, variant)]
        if done[variant]:
            past = [ttf(recs[(e, variant)]) for e in range(1, ep + 1)]
            status = (f"episode {ep}:  {'found' if r['found'] else 'NOT found'} in {ttf(r):.1f} s, "
                      f"{r['lifts']} lift{'s' if r['lifts'] != 1 else ''}   |   average {np.mean(past):.1f} s")
        else:
            status = f"episode {ep}:  searching…"
        d.text((x + 14, y0 + 56), status, font=F_BODY, fill="white", anchor="lm")
        rgb = cv2.cvtColor(cv2.resize(panel, (pw, ph), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        img.paste(Image.fromarray(rgb), (x, y0 + HEAD_H))

    # association table
    ty = y0 + HEAD_H + ph + 20
    d.text((W // 2, ty + 14), "Learned object associations   (red = none  →  green = strong)",
           font=F_CAP, fill=DARK, anchor="mm")
    avail_h = H - ty - 40
    s = min(avail_h / table.shape[0], 1.6)
    tw, th = int(table.shape[1] * s), int(table.shape[0] * s)
    t_rgb = cv2.cvtColor(cv2.resize(table, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    img.paste(Image.fromarray(t_rgb), ((W - tw) // 2, ty + 34))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def done_frame(rec):
    """Index (in the source episode) of the frame where this planner found the target or stopped:
    the source has one frame per SOURCE_DT s of sim time."""
    return int(np.ceil(ttf(rec) / SOURCE_DT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="output folder of viz_transfer.py")
    ap.add_argument("--duration", type=float, default=60, help="target length of the video in seconds")
    args = ap.parse_args()
    recs, n_total = load_results(args.run)
    n_eraser = sum(1 for (e, v), r in recs.items() if v == "greedy" and r["target"] == "eraser")
    ends = {e: {v: done_frame(recs[(e, v)]) for v in ("greedy", "learn")} for e in range(1, n_total + 1)}
    search_frames = sum(max(d.values()) + 1 for d in ends.values())
    budget = (args.duration - n_total * HOLD_S) * FPS - 3 * n_total  # output frames left (minus the exact finish frames)
    speed = max(1, int(np.ceil(search_frames / budget)))
    out = os.path.join(args.run, "learning_and_transfer_presentation.mp4")
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    ep, k, in_hold, written, last = 1, 0, False, 0, None
    for f, hold in segment(os.path.join(args.run, "learning_and_transfer.mp4")):
        if hold and not in_hold:                                   # episode over: result + updated table
            g, a, t = split_source(f)
            gl, al, _ = split_source(last) if last is not None else (g, a, None)
            frame = compose(gl, al, t, ep, n_eraser, n_total, recs, {"greedy": True, "learn": True})
            for _ in range(int(HOLD_S * FPS)):
                vw.write(frame)
                written += 1
        elif not hold:
            if in_hold:                                            # next episode starts
                ep, k = ep + 1, 0
            if ep <= n_total and k <= max(ends[ep].values()):     # skip the tidying-up after both finished
                last = f
                is_end = k == max(ends[ep].values())
                if k % speed == 0 or is_end or any(k == d for d in ends[ep].values()):
                    g, a, t = split_source(f)
                    done = {v: k >= d for v, d in ends[ep].items()}
                    vw.write(compose(g, a, t, ep, n_eraser, n_total, recs, done))
                    written += 1
            k += 1
        in_hold = hold
    vw.release()
    print(f"{out}: {written} frames, {written / FPS:.1f} s at {speed}x for the searches; "
          f"episodes seen {ep} (expected {n_total})")


if __name__ == "__main__":
    main()

"""Reachability map of the shelf: where on each level can the arm put the suction tool on an object?

A probe object is moved over a grid on each level, with nothing else on the shelf, and
shelf_env.reach.Reach tests its suction approaches (only the shelf and table are obstacles).
Prints the reachable fraction per level and a character map (rows = depth, front at the
bottom; columns = across, robot's left on the left), and writes a PNG heat map.

  python -m shelf_env.tools.reach_map                          # medium preset, probes eraser and milk
  python -m shelf_env.tools.reach_map --probe eraser --grid 6 9 --gaps 0.25 0.22 0.20
"""
import argparse
import os

import numpy as np

from shelf_env import layout as L
from shelf_env.env import ShelfEnv
from shelf_env.params import ShelfParams


def reach_map(env, probe, grid=(5, 9)):
    """{level: bool array (n_depth, n_across)} for a probe category."""
    name = L.instance(probe)
    fp = env._fps[name]
    out = {}
    for k in range(env.geom.n_levels):
        box = L.LevelBox(env.params, env.geom, k)
        hx, hy = fp.half
        xs = np.linspace(box.x0 + hx + 0.005, box.x1 - hx - 0.005, grid[0])
        ys = np.linspace(box.y1 - hy - 0.005, box.y0 + hy + 0.005, grid[1])       # robot's left first
        ok = np.zeros(grid, bool)
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                lay = L.ShelfLayout(target=name, target_level=k, mode="open",
                                    placements={name: L.Placement(name, k, L._body_for(fp, np.array([x, y]), 0.0), 0.0)},
                                    levels=[[]] * env.geom.n_levels)
                env._apply(lay)
                env._reach.sync()
                ok[i, j] = env._reach.reachable(name) is not None
        out[k] = ok
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--probe", nargs="+", default=["eraser", "milk"])
    ap.add_argument("--grid", type=int, nargs=2, default=[5, 9], help="depth x across")
    ap.add_argument("--gaps", type=float, nargs="+")
    ap.add_argument("--depth", type=float)
    ap.add_argument("--front-x", type=float)
    args = ap.parse_args()
    over = {k: v for k, v in (("gaps", tuple(args.gaps) if args.gaps else None), ("depth", args.depth),
                              ("front_x", args.front_x)) if v is not None}
    params = ShelfParams.preset(args.preset, check_reach=False, **over)
    params.targets = tuple(dict.fromkeys(list(params.targets) + [p for p in args.probe if p in ("fork", "spoon", "pen", "eraser")]))
    env = ShelfEnv(params)
    env.reset(0)
    print(f"gaps {env.geom.gaps}, depth {env.geom.depth}, front_x {params.front_x}")
    for probe in args.probe:
        maps = reach_map(env, probe, tuple(args.grid))
        print(f"\nprobe {probe}:")
        for k in reversed(range(env.geom.n_levels)):
            ok = maps[k]
            print(f"  level {k} ({params.themes[k]}, gap {env.geom.gaps[k] * 100:.0f} cm): {100 * ok.mean():.0f}% reachable"
                  "   (back row on top, front row at the bottom; robot's left on the left)")
            for row in ok[::-1]:
                print("    " + " ".join("#" if v else "." for v in row))
    env.close()


if __name__ == "__main__":
    main()

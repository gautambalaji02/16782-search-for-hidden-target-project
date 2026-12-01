"""Ground-truth placement model: where each target tends to be, relative to other objects.

GROUND TRUTH. Used only by scene generation (and logging). A planner must not import this
module: the point of the learning experiments is that the robot discovers these
associations from its own finds.

A placement is (relation, anchor object):
  under   the target is under the anchor (anchor must be a hider the target fits under)
  behind  the target lies on the table just past the anchor, as seen from the robot base
          (within 45 deg of the robot-base -> anchor direction; anchor at least BEHIND_MIN_H tall)
  beside  the target lies on the table next to the anchor, on any side

TRUTH[target] lists (relation, anchor category, weight). A scene draws one placement:
with probability EPS uniformly among all feasible (relation, anchor) pairs (so nothing
is impossible), otherwise from TRUTH restricted to the pairs feasible in that scene.
"""
import numpy as np

EPS = 0.15                  # share of placements drawn uniformly over every feasible pair
BEHIND_MIN_H = 0.06         # m, minimum anchor height for "behind"
NEAR_GAP = (0.01, 0.03)     # m, free space between the target and its anchor for behind / beside

# Hand-set "common sense". Kitchen things go with kitchen things, desk things with desk things.
# Pairs that cannot happen in a scene (e.g. the fork does not fit under the ramekin) are skipped.
TRUTH = {
    "fork": [("beside", "spoon", 0.30), ("under", "akita_black_bowl", 0.25), ("beside", "plate", 0.12),
             ("behind", "milk", 0.10), ("behind", "ketchup", 0.08), ("under", "file_box", 0.05),
             ("beside", "ketchup", 0.05), ("under", "pen_stand", 0.05)],
    "spoon": [("beside", "fork", 0.30), ("under", "akita_black_bowl", 0.20), ("beside", "plate", 0.15),
              ("behind", "ketchup", 0.10), ("behind", "milk", 0.10), ("beside", "ketchup", 0.05),
              ("under", "file_box", 0.05), ("under", "pen_stand", 0.05)],
    "pen": [("beside", "pen_stand", 0.25), ("beside", "eraser", 0.20), ("under", "file_box", 0.20),
            ("beside", "black_book", 0.15), ("behind", "file_box", 0.10), ("beside", "stapler", 0.10)],
    "eraser": [("beside", "pen", 0.25), ("under", "file_box", 0.20), ("beside", "black_book", 0.15),
               ("under", "pen_stand", 0.10), ("behind", "file_box", 0.10), ("beside", "stapler", 0.10),
               ("under", "glazed_rim_porcelain_ramekin", 0.10)],
}


def placement_probs(target, feasible):
    """P(relation, anchor instance) over the feasible pairs [(relation, instance, category)].

    Returns an array aligned with `feasible`. Weights of TRUTH pairs are split evenly among
    the instances of that category (there is one of each in these scenes).
    """
    n = len(feasible)
    truth = {(r, c): w for r, c, w in TRUTH.get(target, [])}
    w = np.array([truth.get((r, c), 0.0) for r, _, c in feasible])
    p = np.full(n, EPS / n)
    if w.sum() > 0:
        p += (1 - EPS) * w / w.sum()
    else:
        p = np.full(n, 1.0 / n)
    return p / p.sum()


def true_distribution(target):
    """The TRUTH table for `target` as {(relation, category): weight}, for logging and plots."""
    return {(r, c): w for r, c, w in TRUTH.get(target, [])}

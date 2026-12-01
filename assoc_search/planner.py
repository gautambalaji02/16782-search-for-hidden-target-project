"""Weighted greedy planner: the greedy look-or-lift planner, with cells weighted by learned associations.

Same actions, motion and stopping rule as greedy_search.planner.GreedyPlanner. Only the worth
of a cell changes. Greedy: every viable cell is worth 1. Here:

    score(action) = (probability mass of the viable cells it rules out) / (time it takes)

The probability of the target being at cell x is built from the objects seen so far and the
association weights w (memory.py):

    P(x) = sum over seen objects o, relations r:  w(r, category(o)) * R_{o,r}(x) / |R_{o,r}|
         + w_uniform / N

  R_{o,r}     cells in relation r to object o: "under" its footprint; "beside" a band up to
              NEAR_BAND around it; "behind" the part of that band past it as seen from the
              robot base (tall objects only)
  w_uniform   weight of "other" plus that of every slot whose anchor category has not been
              seen yet (its mass cannot be placed, so it is spread over the whole map)
  N           number of cells; P is scaled so that it is 1 per cell when all weight is
              uniform, so with no knowledge this planner IS the greedy planner.

Ruling out cells (the map's explored / viable test) is the Bayes update for a detector that
does not miss: the posterior is P restricted to viable cells, and every action is compared
on the same P, so normalising it again does not change the choice.

At the end, infer_relation() says how the found target was placed relative to the seen
objects, from the robot's own perception only. That is what gets learned.
"""
import numpy as np

from greedy_search.belief import TABLE_Z
from greedy_search.planner import MIN_GAIN, ROBOT_BASE, GreedyPlanner

from assoc_search.memory import OTHER

NEAR_BAND = 0.06            # m from an object's edge: "beside" / "behind" region
NEAR_FIND = 0.045           # m from an object's edge to the found target's centre: counts as next to it
SURVEY_UP = 0.90 + 0.38     # m, camera height for the look around a found target (table top at 0.90)
TALL = 0.06                 # m: only objects at least this tall can hide something behind them
BEHIND_COS = np.cos(np.deg2rad(45))


def _edge_distance(centers, box):
    """Distance (m) from points (..., 2) to an object's oriented box in the table plane (0 inside)."""
    c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
    d = centers - box["center"]
    lx, ly = d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c
    return np.hypot(np.maximum(np.abs(lx) - box["half"][0], 0), np.maximum(np.abs(ly) - box["half"][1], 0))


def _is_behind(points, box):
    """True where points lie within 45 deg of the robot-base -> object direction, past the object."""
    away = box["center"] - ROBOT_BASE
    away = away / np.linalg.norm(away)
    v = points - box["center"]
    n = np.linalg.norm(v, axis=-1)
    return (v @ away) >= BEHIND_COS * np.maximum(n, 1e-9)


def _tall(box):
    return box["z"][1] - box["z"][0] >= TALL


def region(centers, box, relation):
    """Bool grid R_{o,r}: cells in `relation` to an object with this box."""
    dist = _edge_distance(centers, box)
    if relation == "under":
        return dist == 0
    near = (dist > 0) & (dist <= NEAR_BAND)
    if relation == "beside":
        return near
    if relation == "behind":
        return near & _is_behind(centers, box) if _tall(box) else np.zeros_like(near)
    raise ValueError(relation)


def infer_relation(target_box, boxes, categories, moved):
    """How a found target lies relative to the objects seen (their boxes as first seen).

    under   its centre is inside the footprint of an object that has been lifted (credit 1)
    behind  an object within NEAR_FIND of it is tall and the target is past it
    beside  an object within NEAR_FIND otherwise
    other   nothing seen within NEAR_FIND
    Several objects can be close: the credit is split among them, so the true anchor collects
    credit consistently across episodes while incidental neighbours average out.
    Returns [(relation, anchor category or None, anchor id or None, credit)], credits summing to 1.
    """
    t = np.asarray(target_box["center"], float)
    near = []
    for name, box in boxes.items():
        d = float(_edge_distance(t, box))
        if d == 0 and moved.get(name):
            return [("under", categories[name], name, 1.0)]
        if 0 < d <= NEAR_FIND:
            near.append(name)
    if not near:
        return [(OTHER[0], None, None, 1.0)]
    return [("behind" if _tall(boxes[n]) and _is_behind(t, boxes[n]) else "beside", categories[n], n, 1.0 / len(near))
            for n in near]


class WeightedPlanner(GreedyPlanner):
    def __init__(self, env, rng, weights, **kw):
        """weights: {(relation, category) or OTHER: weight}, e.g. AssociationMemory.weights(target)."""
        self.weights = dict(weights)
        self.box0 = {}                  # id -> box when first seen (objects only move when lifted)
        self._P, self._P_key = None, None
        super().__init__(env, rng, **kw)

    def _absorb(self, obs):
        super()._absorb(obs)
        for name, o in self.map.objects.items():
            if name not in self.box0 and not o["moved"]:
                self.box0[name] = o["box"]

    def density(self):
        """P(x) on the map grid (see module doc), rebuilt when a new object is seen."""
        key = tuple(sorted(self.box0))
        if key != self._P_key:
            self._P, self._P_key = self._build_density(), key
        return self._P

    def _build_density(self):
        centers = self.map.centers
        n_cells = centers.shape[0] * centers.shape[1]
        cats = {n: self.map.objects[n]["category"] for n in self.box0}
        seen = set(cats.values())
        P = np.zeros(centers.shape[:2])
        spread = 0.0                                       # weight spread uniformly
        for slot, w in self.weights.items():
            if slot == OTHER or slot[1] not in seen:
                spread += w
                continue
            regions = [self._region(self.box0[n], slot[0]) for n, c in cats.items() if c == slot[1]]
            regions = [r for r in regions if r.any()]
            if not regions:                                # e.g. "behind" a flat object: nowhere to put it
                spread += w
                continue
            for r in regions:
                P[r] += w / len(regions) / r.sum()
        P += spread / n_cells
        return P * n_cells / P.sum()                       # 1 per cell on average

    def _value(self, mask):
        return float(self.density()[mask].sum())

    def _fallback(self, options, viable):
        """The learned weights leave nothing worth MIN_GAIN, but viable cells may remain where the weights are
        low (an anchor never seen before): search those like greedy (plain cells / s) rather than stop."""
        n = int(viable.sum())
        best = None
        for o in options:
            reveal = o["seen"] if o["kind"] == "view" else o["reveal"]
            cells = n - int(self.map.viable(self.map.explored | reveal).sum())
            if cells >= MIN_GAIN and (best is None or cells / o["time"] > best["score"]):
                best = {**o, "gain": cells, "score": cells / o["time"]}
        return best

    def _region(self, box, relation):
        """R_{o,r} on the map grid (the shelf version also restricts it to the object's level)."""
        return region(self.map.centers, box, relation)

    def _finish(self):
        """Before the usual ending, one survey view above the found target, so the objects around it
        are seen (and can be credited) even when it was spotted from afar. After detection: does not
        change the time to find."""
        t = np.r_[self.found["box"]["center"], SURVEY_UP]
        look = np.r_[self.found["box"]["center"], TABLE_Z]
        m = self.motion
        m.stopped, m.interruptible = False, False
        if m.held is None and m.view_ok(t, look):
            self.status = f"FOUND {self.found['id']}: looking around it"
            m.go_view(t, look)
        super()._finish()

    def relation_of_find(self):
        """infer_relation() for the found target, or None if nothing was found."""
        if self.found is None:
            return None
        cats = {n: self.map.objects[n]["category"] for n in self.box0}
        moved = {n: self.map.objects[n]["moved"] for n in self.box0}
        return infer_relation(self.found["box"], self.box0, cats, moved)

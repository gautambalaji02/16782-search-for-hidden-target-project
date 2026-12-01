"""What the robot has learned about where things are: counts of finds, turned into weights.

Every finished search adds one FIND: the target category, and how it was placed relative to
the objects the robot had seen (its relation and the anchor's category, both inferred from
the robot's own perception, see planner.infer_relation):
    ("fork", "beside", "spoon")       the fork lay next to the spoon
    ("fork", "under", "akita_black_bowl")
    ("fork", "other", None)           nothing seen close to it

No categories or groups are given. Everything below is computed from these finds.

Weights for one target t, over SLOTS s = (relation, anchor category) and "other":

    w(s) = (alpha(s) + n_t(s)) / sum over slots (alpha + n_t)          (Dirichlet posterior mean)

  n_t(s)    finds of t in slot s
  alpha(s)  pseudo-counts before any find of t:
              "other": ALPHA_OTHER, so with no data all weight is on "other", which the planner
                       spreads uniformly: the weighted planner is then exactly the greedy one.
              slots:   TRANSFER * (what OTHER targets suggest, see transfer_prior), so a target
                       that was never searched for borrows from targets it is associated with.
  Thompson sampling draws w ~ Dirichlet(alpha + n) instead of taking the mean, once per
  episode: early on the draws vary a lot (exploration), later they settle on the mean.

Transfer (no hand-made categories): an association graph links categories that were found
together, built only from the finds:
    A[t, c] += 1 for every find of target t with anchor c    (symmetric: A[c, t] += 1 too)
For a target t, the affinity to an anchor c is its direct link plus two-hop links through
any middle category m (e.g. spoon - fork - bowl):
    aff(t, c) = Ahat[t, c] + BETA * sum_m Ahat[t, m] * Ahat[m, c]      (Ahat: rows normalised)
and how an anchor tends to hide things (under / behind / beside) is pooled over all targets:
    rel(r | c) = finds with anchor c and relation r, over all targets (smoothed)
so transfer_prior(t)[(r, c)] = aff(t, c) * rel(r | c), normalised.
"""
import json
import os
from collections import defaultdict

import numpy as np

RELATIONS = ("under", "behind", "beside")
OTHER = ("other", None)
ALPHA_OTHER = 2.0           # pseudo-finds of "other" before any data: how long the planner stays greedy
TRANSFER = 2.0              # pseudo-finds spread over slots by transfer_prior (0: no transfer)
BETA = 0.5                  # weight of two-hop links in the association graph


class AssociationMemory:
    def __init__(self, path=None, transfer=TRANSFER, alpha_other=ALPHA_OTHER, beta=BETA):
        self.path, self.transfer, self.alpha_other, self.beta = path, transfer, alpha_other, beta
        self.finds = []                                   # [{"target", "relation", "anchor", ...}]
        if path and os.path.exists(path):
            with open(path) as f:
                self.finds = json.load(f)["finds"]

    # ------------------------------------------------------------ data

    def add_find(self, target, relation, anchor, credit=1.0, **extra):
        """One find (or a share of one: credit < 1 when several objects were next to the target)."""
        self.finds.append({"target": target, "relation": relation, "anchor": anchor, "credit": credit, **extra})

    def save(self, path=None):
        path = path or self.path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"finds": self.finds}, f, indent=1)

    def counts(self, target):
        n = defaultdict(float)
        for f in self.finds:
            if f["target"] == target:
                n[(f["relation"], f["anchor"]) if f["anchor"] else OTHER] += f.get("credit", 1.0)
        return n

    # ------------------------------------------------------------ transfer

    def graph(self, exclude=None):
        """Association graph: {category: {category: count}}, symmetric, from finds with an anchor
        (leaving out finds of target `exclude`: those already count directly)."""
        A = defaultdict(lambda: defaultdict(float))
        for f in self.finds:
            if f["anchor"] and f["target"] != exclude:
                A[f["target"]][f["anchor"]] += f.get("credit", 1.0)
                A[f["anchor"]][f["target"]] += f.get("credit", 1.0)
        return A

    def affinity(self, target):
        """{anchor category: affinity} from direct and two-hop links (see module doc)."""
        A = self.graph(exclude=target)
        norm = {a: {b: v / sum(row.values()) for b, v in row.items()} for a, row in A.items()}
        aff = defaultdict(float)
        for m, w1 in norm.get(target, {}).items():
            aff[m] += w1                                          # direct
            for c, w2 in norm.get(m, {}).items():
                if c != target:
                    aff[c] += self.beta * w1 * w2                 # through m
        return dict(aff)

    def relation_profile(self, anchor, exclude=None):
        """P(relation | anchor category), pooled over the other targets, smoothed towards uniform.

        "beside" is symmetric: a find of `anchor` beside something also counts as evidence that
        things are found beside `anchor` (a fork found beside a spoon -> a spoon beside a fork)."""
        n = {r: 0.5 for r in RELATIONS}
        for f in self.finds:
            if f["target"] == exclude:
                continue
            if f["anchor"] == anchor and f["relation"] in n:
                n[f["relation"]] += f.get("credit", 1.0)
            elif f["target"] == anchor and f["relation"] == "beside":
                n["beside"] += f.get("credit", 1.0)
        z = sum(n.values())
        return {r: v / z for r, v in n.items()}

    def transfer_prior(self, target):
        """{(relation, anchor): probability} suggested by the other targets' finds; {} if none."""
        p = {}
        for c, a in self.affinity(target).items():
            for r, pr in self.relation_profile(c, exclude=target).items():
                p[(r, c)] = a * pr
        z = sum(p.values())
        return {k: v / z for k, v in p.items()} if z > 0 else {}

    # ------------------------------------------------------------ weights

    def alpha(self, target):
        """Dirichlet pseudo-counts before this target's own finds."""
        a = defaultdict(float)
        a[OTHER] = self.alpha_other
        if self.transfer > 0:
            for k, v in self.transfer_prior(target).items():
                a[k] += self.transfer * v
        return a

    def weights(self, target, rng=None):
        """{slot: weight}, summing to 1. rng given: one Thompson draw; otherwise the posterior mean."""
        a, n = self.alpha(target), self.counts(target)
        slots = sorted(set(a) | set(n), key=str)
        post = np.array([a.get(s, 0.0) + n.get(s, 0.0) for s in slots])
        if rng is None:
            w = post / post.sum()
        else:
            g = rng.gamma(np.maximum(post, 1e-6))                # Dirichlet draw
            w = g / g.sum()
        return dict(zip(slots, w))

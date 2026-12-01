# assoc_search: a search planner that learns where things are

The robot searches the LIBERO table for a hidden target (fork, spoon, pen or eraser). At first it
knows nothing and behaves exactly like the greedy planner in [`greedy_search`](../greedy_search/README.md).
After every find it records where the target was relative to the objects around it (*the fork was
beside the spoon*, *under the bowl*). Those counts become weights, and the weights steer the next
search toward likely places. No categories such as "cutlery" are given: every association comes
from the robot's own finds, and they transfer to new targets through an association graph.

```bash
# repository root, LIBERO venv active (see libero_env/README.md)
python -m assoc_search.demo --view                       # greedy vs trained planner, live + videos
python -m assoc_search.run --episodes 30 --target fork --out assoc_search/out/fork30
python -m assoc_search.analyze assoc_search/out/fork30 --block 10
```

## Contents

1. [The search problem](#the-search-problem)
2. [The scenes](#the-scenes)
3. [The decision rule: probability ÷ time](#the-decision-rule-probability--time)
4. [The probability map](#the-probability-map)
5. [Learning from finds](#learning-from-finds)
6. [Transfer to a new target](#transfer-to-a-new-target)
7. [Benchmarking](#benchmarking)
8. [Results](#results)
9. [Demo and live view](#demo-and-live-view)
10. [Files](#files)

## The search problem

A Franka arm with a wrist camera must detect a hidden target in as little (simulated) time as
possible. Its actions are:

- **look**: move the wrist camera to a pose and see part of the table;
- **lift**: pick up a seen object with suction, park it off the search area, and look under it.

The planner knows only what its camera has seen: the explored table, each seen object's box and
category, and the target's category and size. It never reads the true placement
(`libero_env/world_model.py`, `ground_truth.py`); those are used only to score a search afterwards.

**Belief.** A grid of 1 cm cells over the search area (50 × 80 = 4000 cells). A cell is explored
once a depth pixel showed bare table there within sensing range. With the target's footprint
$K_\theta$ at 8 rotations and the unexplored mask $U$, the cells where the target can still be are

$$V = \bigcup_\theta \big( (U \ominus K_\theta) \oplus K_\theta \big)$$

(erosion keeps centres where the whole target fits, dilation marks every cell such a placement
covers). These are the **viable** cells. A view's effect is predicted by projecting viable cell
centres into the camera and checking range and line of sight against the seen objects' boxes.

## The scenes

`config.use_semantic_scenes()` (called by `run.py`) switches `libero_env` to:

- **Semantic placement.** The target is placed in a *slot* (relation, anchor object) drawn from a
  hidden table, mixed with uniform placement ($\varepsilon = 0.15$). The fork's row: beside spoon
  0.30, under bowl 0.25, beside plate 0.12, behind milk 0.10, behind ketchup 0.08, and a few at
  0.05. Normalised:

  $$P_\text{true}(\text{slot}) = (1-\varepsilon)\,\frac{w_\text{slot}}{\sum_s w_s}$$

  *under* = inside the anchor's footprint; *behind* = 1-3 cm past a tall (≥ 6 cm) anchor, within
  ±45° of the line from the robot base; *beside* = 1-3 cm from the anchor's edge in any direction,
  long axis parallel to it. A placement visible from the start pose is re-drawn.
- **Limited sensing range, 0.36 m.** The target is detected, and table counts as explored, only
  within this distance of the wrist camera. Larger objects are recognised from farther away, so the
  robot sees where the spoon and bowl are before it can see the fork. That is what lets
  associations help.

## The decision rule: probability ÷ time

At each step the planner scores ~40 sampled views and every liftable seen object, and runs the best:

$$\text{score}(a) = \frac{\text{gain}(a)}{\text{time}(a)}, \qquad
\text{gain}(a) = \sum_{x \in V \setminus V'_a} P(x)$$

where $V'_a$ is the viable set predicted after action $a$. Time is estimated as distance / 0.25 m/s
+ 1 s for a view, and travel + 8 s for a lift (pick, park, release).

**Why this ratio.** If the target is in place $i$ with probability $p_i$ and checking it takes
$t_i$, checking $i$ before its neighbour $j$ is better exactly when

$$p_i t_i + p_j (t_i + t_j) < p_j t_j + p_i (t_i + t_j) \iff \frac{p_i}{t_i} > \frac{p_j}{t_j},$$

so the expected time to find is minimised by checking in decreasing $p/t$ (Blackwell's search
result; a special case of the Gittins index, exact for a detector that never misses). Views overlap
and their outcomes are uncertain, so choosing the best ratio one step at a time is a greedy
approximation of that optimal order.

The greedy planner is this rule with $P(x) = 1$ for every cell: gain is the number of viable cells
revealed. The weighted planner changes only $P$.

**Bayes update.** With a detector that does not miss in range, seeing bare table at $x$ sets
$P(x \mid \text{obs}) = 0$ and scales every other cell by the same factor. All actions are compared
on the same $P$, so that factor never changes the choice: restricting $P$ to viable cells is the
full update.

## The probability map

The planner is given weights $w(r, c)$ for slots (relation $r \in$ {under, behind, beside}, object
category $c$) plus $w(\text{other})$. Each seen object $o$ defines regions:

| Relation | Region $R_{o,r}$ |
|---|---|
| under | the object's footprint |
| beside | a band 0-6 cm outside its edge |
| behind | the part of that band past the object as seen from the robot (±45°), tall objects only |

$$P(x) \propto \sum_{(r,c)\ \text{placed}} \frac{w(r,c)}{n_c} \sum_{o:\ \text{cat}(o)=c} \frac{\mathbb{1}[x \in R_{o,r}]}{|R_{o,r}|} \;+\; \frac{w_\text{uniform}}{N}$$

- $n_c$: number of seen objects of category $c$; $N$: number of cells.
- $w_\text{uniform}$ = $w(\text{other})$ plus the weight of every slot whose object has not been
  seen yet (or whose region is empty, e.g. *behind* a flat object). It is spread over the whole map,
  so unseen anchors are not ignored.
- $P$ is scaled to average 1 per cell. **With all weight on "other", $P \equiv 1$ and the planner
  makes exactly the greedy planner's decisions.**
- The map is rebuilt whenever a new object is seen.

## Learning from finds

**What was found where (`infer_relation`).** Using only the robot's own observations (each object's
box as first seen, and which objects it lifted):

- target centre inside the footprint of a lifted object: *under* that object, credit 1;
- otherwise every seen object within 4.5 cm of the target's centre: *behind* (tall and target past
  it) or *beside*, the credit of 1 **split evenly** among them;
- nothing nearby: *other*.

Split credit lets the true anchor accumulate credit across episodes while incidental neighbours
scatter and average out. After a find, one survey view above the target makes sure its neighbours
are seen (after detection, so it does not change the time to find).

**Counts to weights (`memory.py`).** For target $t$ with credit $n_t(s)$ per slot $s$, the weights
are a Dirichlet posterior:

$$\mathbf{w} \sim \text{Dir}\big(\alpha(s) + n_t(s)\big), \qquad
\mathbb{E}[w(s)] = \frac{\alpha(s) + n_t(s)}{\sum_{s'} \alpha(s') + n_t(s')}$$

With no transfer, $\alpha(\text{other}) = 2$ and all other $\alpha = 0$: the first search is greedy,
and early finds move the weights gradually. Example: the first fork search found the fork with a
spoon and a ramekin both nearby (0.5 each), giving other 2/3, beside spoon 1/6, beside ramekin 1/6.

**Thompson sampling.** Each episode uses one draw from the posterior,
$g_s \sim \text{Gamma}(\alpha(s) + n_t(s))$, $w(s) = g_s / \sum g$, instead of the mean. Early
draws vary (exploration); later ones concentrate. `--mean` uses the posterior mean.

## Transfer to a new target

**Association graph.** Every find with an anchor adds an edge target–anchor, weighted by credit
(symmetric). Finds of the new target itself are excluded here. Each node's edges are normalised to
$\hat A(a, \cdot)$, summing to 1.

**Affinity**, direct plus two-hop ($\beta = 0.5$):

$$\text{aff}(t, c) = \hat A(t, c) + \beta \sum_m \hat A(t, m)\, \hat A(m, c)$$

*fork beside spoon* and *fork under bowl* therefore link spoon to bowl through fork.

**Relation per anchor**, pooled over all targets and smoothed:

$$P(r \mid c) = \frac{0.5 + \#\{\text{finds with anchor } c \text{ and relation } r\}}{1.5 + \#\{\text{finds with anchor } c\}}$$

*Beside* is symmetric: *fork beside spoon* also counts as evidence that things lie beside forks.

**Transfer prior and pseudo-counts** ($\tau$ = transfer strength in pseudo-finds, default 2):

$$\pi(r, c) \propto \text{aff}(t, c)\, P(r \mid c), \qquad \alpha(r, c) = \tau\, \pi(r, c), \qquad \alpha(\text{other}) = 2$$

Worked example, spoon from the 30-episode fork memory: the fork's edges are spoon 0.41, bowl 0.21,
...; the spoon's only edge is fork, so aff(spoon, fork) = 1 and aff(spoon, bowl) = 0.5 × 1 × 0.21 =
0.107. With $P(\text{beside} \mid \text{fork}) = 0.95$ and $P(\text{under} \mid \text{bowl}) = 0.87$,
$\pi$ = beside fork 0.74, under bowl 0.072, so the spoon's first search uses beside fork 0.37,
under bowl 0.036, other 0.5. The spoon's own finds then add to these pseudo-counts and take over.

## Benchmarking

All variants run on the **same seeds**: same scene, same hidden target, same random view samples.
Every comparison is therefore paired.

| Variant | Planner |
|---|---|
| `greedy` | the existing greedy planner (with the shared arm fixes, see below) |
| `learn` | weighted planner, learning across episodes; starts from `--memory` if given |
| `scratch` | like `learn`, but with its own empty memory: the baseline for measuring transfer |
| `strong` | like `learn`, stronger transfer ($\tau = 6$, $\beta = 1$) |
| `oracle` | weighted planner with the true hidden table: the best these weights can do (reference) |
| `greedy_orig` | the original greedy, without the arm fixes |

**Metric: time to find (TTF)**, the sim time of the first detection. A search that fails (40-action
limit or nothing worth doing) counts its whole sim time, a lower bound. TTF is heavily skewed
(many finds under 2 s, some over 200 s), so `analyze.py` reports the mean and the median, and per
block of episodes the paired difference to the baseline with its standard error:

$$d_k = \text{TTF}_\text{learner}(k) - \text{TTF}_\text{baseline}(k), \qquad \bar d \pm s_d / \sqrt{n}$$

```bash
# learning curve for one target (~50 min for 3 variants x 30 episodes)
python -m assoc_search.run --episodes 30 --target fork --variants greedy,learn,oracle --out assoc_search/out/fork30
python -m assoc_search.analyze assoc_search/out/fork30 --block 10

# transfer: spoon searches starting from the fork memory, against learning from scratch
python -m assoc_search.run --episodes 10 --seed0 3000 --target spoon --memory assoc_search/pretrained/fork_memory.json \
    --variants scratch,learn,strong --out assoc_search/out/spoon_rep0
# ... repeat with --seed0 3100, 3200, ... into spoon_rep1, spoon_rep2, ...; then pool the repeats:
python -m assoc_search.analyze assoc_search/out/spoon_rep* --block 5
```

Options: `--episodes`, `--seed0` (first scene seed), `--target` (fork, spoon, pen, eraser; default
rotates by seed), `--variants`, `--memory`, `--mean`, `--view`, `--scene shelf` (Shubham's shelf;
see [`shelf_search`](../shelf_search/README.md)) and `--preset` (shelf difficulty). Output in `--out`: `episodes.jsonl`
(one line per variant and episode) and the learners' memories. Runs are resumable: finished
(variant, seed) pairs are skipped. **Run one simulation at a time**; two at once have crashed a
laptop.

**Shared arm fixes.** Every variant except `greedy_orig` uses `GreedyPlanner(peek=True, retry=True)`:
look under a lifted object after parking it, retry a failed grasp once, safer grasps and camera roll.
These keep the comparison about planning rather than grasp failures; see
[`greedy_search/README.md`](../greedy_search/README.md#fixes---fixes-off-by-default).

## Results

**One target: 30 fork searches** (`fork30`, seeds 1000-1029)

| Variant | Mean TTF | Median TTF |
|---|---|---|
| greedy | 50.3 s | 9.6 s |
| learn | 22.8 s | 5.2 s |
| oracle | 24.2 s | 4.4 s |

Learning from nothing, the weighted planner halves the mean search time and reaches the oracle
within about ten episodes. Most of the gain is *under bowl*: greedy leaves the bowl for last
(lifting costs 8 s and reveals only the bowl's footprint), which cost it 140-220 s on those scenes.
Learned weights after 30 finds: beside spoon 0.37, under bowl 0.19, other 0.10, beside plate 0.07
(true: 0.26, 0.21, 0.15, 0.10).

**Transfer: spoon from the fork memory** (5 repeats × 10 episodes, seeds 3000-3409, 50 paired
scenes)

| Variant | Found | Mean TTF | Median TTF |
|---|---|---|---|
| scratch | 92% | 55.0 s | 11.8 s |
| learn ($\tau = 2$) | 92% | 46.9 s | 9.9 s |
| strong ($\tau = 6$) | 88% | 55.1 s | 8.3 s |

| Episodes | learn − scratch | strong − scratch |
|---|---|---|
| 1-5 | **−19.8 ± 7.3 s** | −5.3 ± 12.0 s |
| 6-10 | +3.5 ± 6.7 s | +5.3 ± 5.4 s |

Transfer saves about 20 s per search in the first five spoon searches (2.7 standard errors), the
window where a scratch learner knows nothing; after that the spoon's own finds dominate and the gap
closes. Strong transfer overcommits to *beside fork* (0.45) and underweights *under bowl* (0.09,
true 0.17), so it does not help.

## Demo and live view

```bash
python -m assoc_search.demo                        # seed 1028: greedy 211 s / 6 lifts vs learned 32 s / 1 lift
python -m assoc_search.demo --seed 1003 --view     # watch live
python -m assoc_search.demo --view --no-video      # live only, no files
```

- Runs greedy and the weighted planner (posterior mean of `pretrained/fork_memory.json`) on the same
  scene, and writes `out/videos/seed<seed>_<target>_<variant>.mp4` (2× real time).
- `--view` opens two windows: the MuJoCo scene, and the planner window (wrist camera | side view |
  planner map, with the chosen action and its score underneath). Map colours: light = explored,
  orange = viable, blue = under a seen object, magenta ring = next camera pose.
- Seeds 1000-1029 are in the pretrained memory's training data, so they show trained behaviour,
  not a held-out test. Good scenes: 1028, 1007, 1004, 1003 (fork under the bowl).
- `--view` also works with `assoc_search.run`.

## Files

| File | Role |
|---|---|
| `planner.py` | `WeightedPlanner` (subclass of `GreedyPlanner`), regions, probability map, `infer_relation` |
| `memory.py` | `AssociationMemory`: finds, Dirichlet weights, association graph, transfer prior |
| `run.py` | experiments: variants on the same seeds, resumable, `episodes.jsonl` |
| `analyze.py` | tables (overall, per block, paired differences) and learning-curve plot |
| `demo.py` | greedy vs trained planner on one scene: videos and live view |
| `pretrained/fork_memory.json` | finds from the 30-episode fork run, for the demo and transfer |

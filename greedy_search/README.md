# greedy_search — greedy look-or-lift planner for the LIBERO scene

Finds the hidden target in [`libero_env`](../libero_env/README.md). At every step
it picks the single action that rules out the most possible target locations per
second: either **look** (move the wrist camera to a view) or **lift** (pick up an
object it has seen and park it off the search area).

```bash
# from the repository root, in the libero conda env (see libero_env/README.md for GPU setup)
python -m greedy_search.planner --seed 0                     # -> greedy_search/out/seed000_fork.mp4
python -m greedy_search.planner --seed 3 --suffix v2         # -> seed003_eraser_v2.mp4 (new name, nothing overwritten)
python -m greedy_search.planner --seed 1 --no-video
```

## What the planner knows

| Part | Knows | Source |
|---|---|---|
| Task level (`planner.py`, `belief.py`) | The explored map, the objects seen so far (true box once seen), and the target's category and size | `env.observe()` (oracle perception), `env.target_spec()` |
| Motion level (`motion.py`) | Every obstacle's box | `env.get_collision_scene()`, used only to keep the arm safe. A move just succeeds or fails. |
| Neither | Where the target is, and which object hides it | `ground_truth.py` is only read after the search, for logging |

## Belief (`belief.py`)

- **Map.** 1 cm cells over the search area (x -0.35 to 0.15, y -0.40 to 0.40). A
  cell is *explored* once a wrist depth pixel showed bare table in it. Cells
  under objects stay unexplored until the object is lifted.
- **Target size.** The planner only cares about cells where the target can still
  fit. For 8 rotations, the target's footprint is a small kernel. A placement is
  possible if the whole footprint lies on unexplored cells (erosion), and the
  cells it covers are *viable* (dilation). Unexplored pockets too small for the
  target count for nothing.
- **View prediction.** It projects cell centres into the camera and
  checks the line of sight against the **seen** objects' boxes. Unseen objects
  are not in this model, so early predictions can be optimistic. The map is
  always updated from what the camera actually saw.

## Decision rule (`planner.py`)

```
gain  = viable cells now - viable cells after the action
score = gain / estimated time (s)
```

- **View options.** 40 sampled camera poses, each aimed at a random viable
  cell:
  - 25-35 cm away, 55-85° elevation, within ±60° of "toward the robot";
  - poses that would bring the arm too close to an object are rejected.
- **Lift options.** Every seen object not yet moved that has somewhere to park:
  - gain counts the viable cells under its footprint;
  - time is travel plus a fixed 8 s for the pick and place.
- **Execution.** The best option runs, and the camera observes every 4 sim
  steps on the way.
  - A **view** stops as soon as the target is detected.
  - A **lift** always finishes: pick, carry, set down, release.
- **Stopping.** The target is detected; nothing viable is left; the best gain
  is below 3 cells; or 15 actions have been taken.

**Ending once the target is found:** anything held is put down at a parking
spot, then the camera, with the gripper empty, goes to about 18 cm above the
target, looking at it. The episode ends there.

## Motion (`motion.py`)

- **Paths.** A path goes straight if it is clear; otherwise it goes up to a safe
  height, across, and down. "Clear" means:
  - every object box grows by 6 cm (`INFLATE`);
  - the camera, the middle of the hand, the gripper tip and, while carrying, the
    carried object's bottom corners all stay outside the grown boxes.

  The arm's upper links (elbow, forearm) are not checked.
- **Suction pick.**
  - The fingers close into a probe.
  - It comes straight down 1 cm inside the object's edge nearest the robot. That
    point is on a rim or a top surface, and it shortens the reach.
  - The first contact attaches the object. If it touched the wrong object, it
    lets go and the lift fails.
  - A failed lift is not retried.
- **Parking.** Six spots along the table's side edges, outside the search area.
  The object's real footprint must fit there, on the table and clear of other
  objects; it is turned 90° in the hand if that helps. Its centre is placed on
  the spot.

## Video

The video shows three panels: the wrist camera, the side view and the planner
map. Below them is a two-line text band:

- **Line 1:** the chosen action and why. For example:
  `#3 VIEW: +56 viable cells in ~1.6s = 35 cells/s (best of 38 views, 4 lifts)`.
- **Line 2 (magenta):** the next pose. For a view, the camera goal and where it
  looks. For a lift, the suction point and the parking spot.

The magenta ring marks the next pose on the side view and on the map, with a
line to the look point. An × marks the parking spot during lifts. The yellow dot
is the camera now, and a green circle marks the found target.

**Map colours:** light = explored, orange = viable, blue = under a seen object.

Playback is 10 fps. Each frame covers 0.2 s of sim, so the video runs at 2× real time.

## Fixes (`--fixes`, off by default)

`python -m greedy_search.planner --seed 0 --fixes`, or `GreedyPlanner(peek=True, retry=True)`.
Without the flag the planner behaves exactly as described above.

- After a lift, look at the uncovered spot. The carried object hides it from the wrist camera.
- Retry a failed grasp once.
- Do not count a view's cells again if the view revealed nothing.
- When every parking spot is taken, put a parked (already searched) object back where it stood.
- Before a grasp, return to the start pose, which unwinds the wrist. Approach with suction off,
  abort if the hand cannot get above the object, and pick the suction point (top centre or an
  edge) and hand rotation clear of tall neighbours.
- Keep the camera roll near the start orientation, so views facing the robot do not roll the
  wrist into its limits.

## Known limitations

- **No retry after a failed lift.** A failed grasp is never retried. If that
  object was the hider, the search stalls: the eraser run under the ramekin
  ended this way.
- **No zone knowledge.** Greedy ignores zones and object meaning. That is for
  the planned association-based planner.
- **Run time.** A run takes about 1-6 minutes on the GPU. LIBERO renders every
  camera on every step, so turning that off (rendering only when the planner
  observes) would speed it up several times.

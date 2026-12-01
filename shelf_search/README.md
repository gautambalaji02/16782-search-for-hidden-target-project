# shelf_search: the search planners on the shelf

Runs the greedy and weighted planners ([`greedy_search`](../greedy_search/README.md),
[`assoc_search`](../assoc_search/README.md)) on the shelf scene from [`shelf_env`](../shelf_env/README.md).
The decision rule is unchanged (value of the viable cells an action rules out ÷ time); what changes
is the map, the view model and the arm motion.

```bash
python -m assoc_search.run --scene shelf --target fork --episodes 10 --seed0 100 --variants greedy,learn --out assoc_search/out/shelf_rep0
python -m assoc_search.run --scene shelf --preset hard --target fork ...      # harder shelf
```

`--scene table` (the default) is the original table scene, unchanged.

## Map and views (`map.py`)

- **One grid per level.** Each level's inside (depth × width, 1 cm cells) at its floor height. The
  grids are stacked in one array with explored separator rows, so the viable-cell erosion/dilation
  never straddles two levels. Free floor comes from `observe()["surface_xyz"]`.
- **View prediction** projects each cell at its own floor height. The shelf's boards and panels block
  the view, along with the seen objects.
- **Regions** for the weighted planner (under / beside / behind) and the relation learned after a find
  only use objects on the same level.

## Motion (`motion.py`)

- **Start pose.** shelf_env's home pose leaves joint 2 at its limit, so the search first switches to a
  comfortable configuration in front of the middle level (IK seeded from the Panda's usual posture).
- **Views are IK-checked.** A view counts only if damped least-squares IK on the wrist camera finds a
  collision-free arm pose (`shelf_env.reach`'s clearance test). Few poses near the shelf pass, so
  each decision samples 80 views (up to 80° to the side) and IK-checks the 20 best.
- **Joint-space paths.** Straight, through the start configuration, or RRT-Connect (with shortcuts),
  all checked with `reach.clear`. The OSC controller follows the path: camera waypoints from forward
  kinematics, and the controller's null-space posture moving along the path.
- **Lifts.** Suction approaches from `shelf_env.reach` (from straight down to straight in), tried
  from above first. Approach with suction on until the object attaches, retract the same way, park
  it on the table beside the shelf (a 20-spot grid), then look into the uncovered spot. If the cup
  does not attach (e.g. from above, over an open bin), up to 3 approaches are tried. If no table spot
  is reachable, the object is set aside on its own level, on floor already searched; failing that it
  is put back where it was. Objects with no reachable approach are not offered again.
- **Lift value** counts the viable cells under the object and the 8 cm band behind it.

## Scene rule

The target is never hidden under or behind an object that cannot be picked: `shelf_env` rejects a
layout whose cover has no reachable suction approach with every other object in place
(`ShelfParams.cover_pickable`, on by default).

## Results: greedy vs weighted (medium preset, target fork)

3 repeats × 10 episodes (seeds 100-109, 200-209, 300-309). Each repeat starts the weighted learner
from scratch; both planners see the same scenes. Time to find (simulated seconds; a miss counts its
full search time):

| Episodes | n | Greedy | Weighted | Weighted − greedy | Weighted faster / slower |
|---|---|---|---|---|---|
| all | 30 | 44.8 s | 33.5 s | −11.3 ± 7.2 s | 10 / 2 |
| hidden targets | 18 | 71.8 s | 53.3 s | −18.5 ± 11.8 s | 9 / 2 |
| episodes 1-5 (little learned yet) | 15 | 50.5 s | 47.8 s | −2.7 ± 4.8 s | 2 / 1 |
| episodes 6-10 | 15 | 39.0 s | 19.2 s | −19.9 ± 13.4 s | 8 / 1 |
| episodes 6-10, hidden | 8 | 70.2 s | 33.5 s | −36.6 ± 24.2 s | 7 / 1 |

(± is the standard error of the paired difference.) Found 58 / 60. Lifts per episode: 1.9 greedy,
1.3 weighted (0.9 in episodes 6-10). After a few finds under the screw bin and the bowl, the weighted
planner lifts those first and finds the fork in one lift.

The two misses: greedy on seed 207 (ran out of actions, 9 lifts), and weighted on seed 306, the fork
under a file box. No fork had been under a file box before, so the learned weights rated it low and
the planner spent its 15 actions on the anchors it had learned. A learned prior costs time when the
scene breaks the pattern. When the weights rate everything left below `MIN_GAIN` but viable cells
remain, the weighted planner falls back to plain cells per second instead of stopping.

## Limits

- The bottom level is only partly visible: the shelf stands 41 cm in front of the robot base and the
  arm cannot fold low enough to look in from the front.
- Some objects (e.g. the file box on the bottom level) have no reachable suction approach.
- Time estimates for lifts are rough (a fixed 8 s plus travel); RRT paths make durations vary, so
  the same seed can take different times from run to run.
- Only about 3-4 of the table's parking spots are reachable for a given grasp.
- The oracle variant needs the table's placement table and is not available on the shelf. Shelf
  placement does not depend on the target, so there are fewer associations to learn than on the
  semantic table.

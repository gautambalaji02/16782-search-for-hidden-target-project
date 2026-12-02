# 16782-search-for-hidden-target-project

A robot arm with a wrist camera searches a table or shelf for a small target hidden under or behind
other objects. Two planners are compared:

- **Greedy** ([`greedy_search`](greedy_search/README.md)): at each step, look or lift, whichever
  rules out the most possible target locations per second.
- **Object-association** ([`assoc_search`](assoc_search/README.md)): the same decision rule, but it
  learns from past finds where targets tend to be (*beside the spoon*, *under the bowl*) and
  weights the search toward those places.

| Folder | What it is |
| --- | --- |
| [`libero_env`](libero_env/README.md) | LIBERO kitchen-table scene with a hidden target |
| [`greedy_search`](greedy_search/README.md) | greedy look-or-lift planner |
| [`assoc_search`](assoc_search/README.md) | association-learning planner, experiments, live demo |
| [`shelf_env`](shelf_env/README.md), [`shelf_search`](shelf_search/README.md) | shelf scene and the planners on it |
| [`kinova_mujoco`](kinova_mujoco/README.md) | standalone Kinova Gen3 model (separate, has its own requirements) |

## Setup

Python 3.10 with a venv. LIBERO is installed from PyPI (`libero`, the packaged
[lerobot-libero](https://github.com/huggingface/lerobot-libero)), so no clone of the LIBERO repo is needed.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -U pip
CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install -r requirements.txt
```

The first scene you build downloads LIBERO's assets (about 420 MB) into `~/.cache/libero/assets`.

Two things that break the install or every run:

- **`CMAKE_POLICY_VERSION_MINIMUM=3.5`**: `egl_probe` (pulled in by robomimic) fails to build with
  CMake 4 (`Compatibility with CMake < 3.5 has been removed`). The variable lets CMake 4 build it.
- **`mujoco==3.2.3`**: robosuite 1.4.0 does not work with newer MuJoCo. Every scene fails with an
  `AssertionError` in `get_joint_qpos_addr`. If something upgrades MuJoCo, run
  `pip install mujoco==3.2.3` again.

Rendering: `export MUJOCO_GL=egl` for the GPU, or `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa` for
the CPU. On the ASUS G14, apply the GPU power fix in [`libero_env/README.md`](libero_env/README.md#rendering-gpu-or-cpu)
before long GPU runs. `EGLError` tracebacks printed when a process exits are harmless.

## Run the live demo (greedy vs association planner)

From the repository root, with the venv active:

```bash
export MUJOCO_GL=egl
python -m assoc_search.live_demo --memory assoc_search/pretrained/fork_memory.json --port 8765
```

Open <http://127.0.0.1:8765> and pick a target. Both planners get the same new scene and race to
find the target. The page shows each planner's wrist camera, side view and planner map live, and
below that the learned association table and the weights the association planner starts with.

Always pass a memory that exists. The default, `assoc_search/out/demo_train/memory.json`, is not in
the repository. If the file is missing, the memory starts empty and the association planner behaves
exactly like greedy. The startup line prints how many finds were loaded. `pretrained/fork_memory.json`
covers only the fork. To train the full demo memory (all targets) first:

```bash
python -m assoc_search.train_demo --phases pen:10 fork:15 spoon:15 --out assoc_search/out/demo_train
python -m assoc_search.live_demo                 # now uses that memory
```

## Other entry points

```bash
python -m assoc_search.demo --view                 # greedy vs trained on one scene: MuJoCo windows + videos
python -m greedy_search.planner --seed 0           # greedy alone -> greedy_search/out/seed000_fork.mp4
python -m assoc_search.run --episodes 30 --target fork --variants greedy,learn,oracle --out assoc_search/out/fork30
python -m assoc_search.analyze assoc_search/out/fork30 --block 10
```

Each folder's README has the details.

# Multi-Agent UAV Waypoint Navigation

Version: `2.2.2`

This repository contains a runnable cooperative UAV waypoint-navigation project built on `gym-pybullet-drones` and PyTorch. The main workflow covers environment simulation, MAPPO training, deterministic evaluation, artifact export, and offline visualization.

## Example Results

The figures below show generated artifacts from the repository workflow, including training curves, evaluation summaries, trajectory plots, and linked replay videos.

### Training Curves

| Training Reward Curve | Success Rate |
| --- | --- |
| ![Training Reward Curve](docs/images/reward_curve.png) | ![Success Rate](docs/images/success_rate.png) |

| Waypoint Completion Rate | Collision Rate |
| --- | --- |
| ![Waypoint Completion Rate](docs/images/completion_rate.png) | ![Collision Rate](docs/images/collision_rate.png) |

### Evaluation Curves

| Evaluation Reward Curve | Evaluation Success Rate |
| --- | --- |
| ![Evaluation Reward Curve](docs/images/eval_reward_curve.png) | ![Evaluation Success Rate](docs/images/eval_success_rate.png) |

| Evaluation Completion Rate | Best Checkpoint Progress |
| --- | --- |
| ![Evaluation Completion Rate](docs/images/eval_completion_rate.png) | ![Best Checkpoint Progress](docs/images/c_best_checkpoint_progress.png) |

### Trajectory Visualizations

| Agent Trajectories (3D) | Agent Trajectories (XY) |
| --- | --- |
| ![Agent Trajectories (3D)](docs/images/trajectories_3d.png) | ![Agent Trajectories (XY)](docs/images/trajectories_xy.png) |

### Cross-Run Summaries

![Evaluation Progress Across Runs](docs/images/c_eval_progress_across_runs.png)

### Video Replays

Click the thumbnails below to open the stored replay files:

| Evaluation Episode Replay | GUI Screencast |
| --- | --- |
| [![Evaluation Episode Replay](docs/images/trajectories_xy.png)](docs/videos/eval_episode.mp4) | [![GUI Screencast](docs/images/trajectories_3d.png)](docs/videos/gui_screencast.webm) |

Direct links:

- [Evaluation episode replay (MP4)](docs/videos/eval_episode.mp4)
- [GUI screencast (WebM)](docs/videos/gui_screencast.webm)

The maintained end-to-end path is:

- `configs/default.yaml`
- `scripts/train.py`
- `scripts/evaluate.py`
- `scripts/demo_waypoints.py`
- `scripts/demo_policy.py`
- `scripts/visualize.py`
- `scripts/visualize_trajectories.py`
- `src/training/mappo_runner.py`

The repo is intentionally clean by default. Training outputs such as `results/`, `checkpoints/`, `logs/`, and temporary stability runs are generated at runtime and are gitignored.

## What The Project Does

The task is cooperative waypoint navigation for multiple quadrotors inside a bounded 3D workspace.

Each agent must:

- move through a sequence of waypoints
- avoid close inter-agent encounters
- make forward progress efficiently
- finish the mission within the episode budget

At a high level:

- PyBullet and `gym-pybullet-drones` handle the physical simulation
- a waypoint environment adds mission logic, rewards, metrics, and trajectory export
- a MAPPO-style learner provides decentralized actors with a centralized critic

## Current Defaults

The default experiment in [configs/default.yaml](configs/default.yaml) currently uses:

```yaml
environment:
  num_agents: 3
  num_waypoints: 5
  waypoint_radius: 0.5
  collision_distance: 0.3
  max_episode_steps: 1400
  action_type: "vel"
  observation_type: "kin"

agent:
  hidden_dim: 256
  num_layers: 3
  lr_actor: 0.0003
  lr_critic: 0.001
  rollout_episodes: 4
  ppo_epochs: 4
  action_guidance_train: true
  action_guidance_eval: true
  action_guidance_train_strength: 0.8
  action_guidance_eval_strength: 0.9
  device: "cpu"

training:
  num_episodes: 200
  curriculum: false
  heuristic_warmstart: false
```

Two defaults are especially important:

- `curriculum: false` means training uses the same difficulty from episode 1 onward
- `heuristic_warmstart: false` means there is no imitation pretraining before PPO

## Repository Layout

```text
MARL UAV Simulation/
├── configs/
│   └── default.yaml
├── scripts/
│   ├── _common.py
│   ├── check_gpu.py
│   ├── demo_policy.py
│   ├── demo_waypoints.py
│   ├── evaluate.py
│   ├── smoke_test.py
│   ├── train.py
│   ├── visualize.py
│   └── visualize_trajectories.py
├── src/
│   ├── agents/
│   ├── core/
│   ├── environments/
│   ├── evaluation/
│   ├── training/
│   ├── utils/
│   └── visualization/
├── CHANGELOG.md
├── README.md
├── VERSION
├── requirements.txt
└── setup.py
```

The main runnable path lives under `scripts/` and `src/training/mappo_runner.py`.

The repository also contains broader framework-oriented modules under `src/core/`, `src/training/trainer.py`, `src/training/callbacks.py`, and `src/evaluation/`. Those are useful for extension, but the default scripts do not depend on every generic helper in that layer.

## Installation

The safest setup is a local virtual environment in the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

If `gym-pybullet-drones` fails to install from PyPI in your environment, install the upstream package directly:

```bash
python -m pip install --no-deps https://github.com/utiasDSL/gym-pybullet-drones/archive/refs/heads/main.zip
```

The helper in `scripts/_common.py` automatically re-execs into `.venv/bin/python` when a repository-local `.venv/` exists, so the scripts can be launched directly from the project root without manually activating the environment every time.

## Quick Start

Run a basic end-to-end sanity check:

```bash
python scripts/smoke_test.py
```

Run the heuristic controller:

```bash
python scripts/demo_waypoints.py --gui
```

Train a model:

```bash
python scripts/train.py --config configs/default.yaml
```

Evaluate the saved best checkpoint after training:

```bash
python scripts/evaluate.py --config configs/default.yaml --model checkpoints/best_model.pth
```

Replay a trained policy in the GUI:

```bash
python scripts/demo_policy.py --config configs/default.yaml --model checkpoints/best_model.pth --gui
```

Refresh plots from a training run:

```bash
python scripts/visualize.py --results-dir results
```

Visualize a saved trajectory artifact:

```bash
python scripts/visualize_trajectories.py --trajectory results/trajectories/eval_best_episode.npz
```

## Scripts

### `scripts/smoke_test.py`

Runs a short non-GUI validation of:

- environment creation
- action stepping
- one training rollout
- one PPO update

Use this first when you want to confirm dependencies and tensor shapes are healthy.

### `scripts/demo_waypoints.py`

Runs the built-in heuristic controller. This is the easiest way to verify:

- PyBullet GUI rendering
- waypoint placement
- mission progression
- collision accounting

### `scripts/train.py`

Runs training with:

- seeded environment creation
- periodic checkpoint saves
- periodic deterministic evaluation
- CSV and JSON metric export
- plot generation
- trajectory export for train/eval examples

Optional flags:

- `--episodes` to override the training episode count
- `--resume` to load a checkpoint before continuing
- `--seed` to override the environment seed

### `scripts/evaluate.py`

Runs deterministic evaluation of a saved checkpoint and writes summary artifacts under the results directory.

Useful flags:

- `--episodes`
- `--render`
- `--save-video`
- `--output`
- `--seed`

### `scripts/demo_policy.py`

Runs a saved trained policy in the simulator and writes `results/trajectories/policy_demo_episode.npz`.

### `scripts/visualize.py`

Offline wrapper for:

- regenerating training plots from `results/train/metrics.csv`
- plotting a supplied trajectory
- optionally exporting a trajectory video

### `scripts/visualize_trajectories.py`

Focused trajectory visualizer for `.npz` rollout artifacts.

### `scripts/check_gpu.py`

Reports whether the current PyTorch build can see an accelerator and is especially helpful for ROCm / AMD troubleshooting.

## Environment

The task environment is implemented in [src/environments/waypoint_env.py](src/environments/waypoint_env.py).

Key environment features:

- random waypoint sampling inside configurable workspace bounds
- mission state per agent
- waypoint-visit bookkeeping
- collision counting
- trajectory history export
- optional GUI waypoint markers

The default observation is local kinematic state plus mission context.

For `num_waypoints = 5`, each agent observes 26 values:

- position: 3
- linear velocity: 3
- roll, pitch, yaw: 3
- angular velocity: 3
- relative vector to current target waypoint: 3
- distance to current target: 1
- normalized waypoint index: 1
- waypoint-visited flags: 5
- nearest-neighbor relative vector: 3
- nearest-neighbor distance: 1

The default action mode is `VEL`, with 4 values per agent:

- desired direction `x`
- desired direction `y`
- desired direction `z`
- normalized speed

## Reward Function

The waypoint environment uses a shaped cooperative reward with the following default coefficients:

- waypoint bonus: `+25.0`
- progress reward: `+8.0 * clip(previous_distance - current_distance, -1, 1)`
- best-progress reward: `+4.0 * clip(best_distance_so_far - current_distance, 0, 0.5)`
- collision penalty on new contact: `-15.0`
- ongoing-collision scale: `0.05` of the new-contact penalty while the same pair remains in contact
- effort penalty: `-0.005 * ||action||`
- time penalty: `-0.003`

The effective team reward is the sum of the per-agent shaped rewards.

Reported episode metrics include:

- episode return
- success flag
- completion rate
- collision count
- waypoint visits
- path length
- minimum inter-agent distance
- reward-term breakdowns

## Learning Setup

The main training implementation is in [src/training/mappo_runner.py](src/training/mappo_runner.py) and [src/agents/mappo/mappo_agent.py](src/agents/mappo/mappo_agent.py).

The model uses:

- decentralized actors operating on per-agent observations
- a centralized critic operating on the joint observation
- PPO-style clipped policy updates
- generalized advantage estimation
- full-episode on-policy rollouts

The current training path also uses heuristic action guidance.

That guidance:

- blends policy output with a stronger waypoint-following PD-style controller
- can be enabled separately for train and eval
- has configurable strengths in `default.yaml`
- is not the same thing as warmstart

Warmstart is optional imitation pretraining from the heuristic controller, but it is currently disabled by default.

Curriculum learning support also exists in `src/training/mappo_runner.py` and `src/training/curriculum.py`, but it is currently disabled in the default config.

## Training Outputs

After a training run, the project creates these runtime artifacts:

- `checkpoints/best_model.pth`
- `checkpoints/latest.pth`
- `checkpoints/best_model_metadata.json`
- `results/train/metrics.csv`
- `results/train/summary.json`
- `results/train/config.yaml`
- `results/train/config.json`
- `results/eval/metrics.json`
- `results/eval/episode_metrics.csv`
- `results/plots/*.png`
- `results/trajectories/*.npz`

These files are generated, not committed. The repository is meant to be clean before you train.

## Configuration Guide

The main configuration groups are:

- `environment`
- `agent`
- `training`
- `evaluation`
- `visualization`

Common knobs to change:

- `environment.num_agents`
- `environment.num_waypoints`
- `environment.max_episode_steps`
- `agent.device`
- `agent.action_guidance_train_strength`
- `agent.action_guidance_eval_strength`
- `training.num_episodes`
- `training.curriculum`
- `training.heuristic_warmstart`
- `evaluation.num_episodes`

Typical examples:

Train longer:

```bash
python scripts/train.py --config configs/default.yaml --episodes 500
```

Run with a different seed:

```bash
python scripts/train.py --config configs/default.yaml --seed 42
```

Evaluate a checkpoint without writing to the default output root:

```bash
python scripts/evaluate.py \
  --config configs/default.yaml \
  --model checkpoints/best_model.pth \
  --output custom_results/eval
```

## Visualization

The plotting and replay utilities live under `src/visualization/`.

The default training/evaluation workflow can generate:

- reward and completion plots
- success and collision plots
- top-down and 3D trajectory figures
- optional MP4 replay videos

Trajectory artifacts are stored as compressed `.npz` files so they can be re-plotted later without rerunning the simulator.

## GPU Notes

PyBullet simulation remains CPU-side. Only the neural network portion can use an accelerator.

Set the device in the config with one of:

- `cpu`
- `cuda`
- `mps`
- `auto`

For ROCm systems, PyTorch still reports the accelerator through `torch.cuda`.

Use:

```bash
python scripts/check_gpu.py
```

If ROCm access is blocked by Unix group membership, the script will help point that out.

## Optional Components

The repository also includes:

- `src/environments/safe_env.py` for safety-oriented environment extensions
- `src/evaluation/benchmarks.py` and `src/evaluation/evaluator.py` for broader evaluation utilities
- `src/core/` and `src/training/trainer.py` for a more generic framework layer

These modules are not required for the main waypoint training workflow, but they are available if you want to extend the project.

## Troubleshooting

If `python scripts/train.py` or related commands fail, the usual checks are:

- run `python scripts/smoke_test.py`
- verify `gym-pybullet-drones`, `pybullet`, `torch`, `pandas`, and `matplotlib` are installed in `.venv`
- confirm that the configured `device` is supported by the local PyTorch build
- start with `gui: false` if GUI rendering is unstable in your session

If evaluation commands complain about a missing model, train first so `checkpoints/best_model.pth` exists.

## License And Packaging Notes

The repository includes a `setup.py`, but the primary usage model is still running the provided scripts from the repository root.

If you package or publish the project later, review the placeholder metadata in `setup.py` such as the package URL and author fields before distribution.

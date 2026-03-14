# Multi-Agent UAV Waypoint Navigation

Version: `2.1.1`

This repository contains a runnable cooperative multi-agent UAV waypoint navigation project built on `gym-pybullet-drones`, with MAPPO training, evaluation, visualization, demos, and saved reusable analysis artifacts.

## Repository Status

The repository now has a clean end-to-end execution path:

- `python scripts/smoke_test.py`
- `python scripts/demo_waypoints.py --gui`
- `python scripts/train.py --config configs/default.yaml`
- `python scripts/evaluate.py --config configs/default.yaml --model checkpoints/best_model.pth`
- `python scripts/visualize_trajectories.py --trajectory results/trajectories/eval_best_episode.npz`
- `python scripts/demo_policy.py --config configs/default.yaml --model checkpoints/best_model.pth --gui`

If you need a concise project summary, describe it as:

- a multi-agent UAV waypoint navigation project
- using PyBullet-based drone simulation
- with a MAPPO learning architecture
- plus supporting modules for evaluation, logging, and visualization

## What The Project Models

The task is cooperative waypoint navigation for multiple UAVs. Each drone must move through a sequence of waypoints inside a bounded 3D workspace while avoiding close inter-agent encounters and minimizing inefficient motion.

At a high level, the system has two layers:

- Simulation layer: UAV dynamics and stepping are handled through `gym-pybullet-drones` and PyBullet.
- Learning layer: policies and value functions are implemented in PyTorch through a MAPPO-style centralized-training, decentralized-execution setup.

## Core Components

### 1. Waypoint Environment

Main file: `src/environments/waypoint_env.py`

The environment extends `MultiHoverAviary` from `gym-pybullet-drones` and adds waypoint navigation logic:

- random waypoint generation inside configurable workspace bounds
- per-agent waypoint tracking
- reward shaping for progress, completion, efficiency, and collision avoidance
- trajectory logging for later visualization

The default environment parameters are defined in `configs/default.yaml`:

- `num_agents: 3`
- `num_waypoints: 5`
- `waypoint_radius: 0.5`
- `collision_distance: 0.3`
- `max_episode_steps: 1000`

### 2. Observation Design

Each agent observation conceptually combines:

- base drone state from the PyBullet aviary
- current target waypoint coordinates
- distance to the current target waypoint
- waypoint visitation status

The implementation is designed so that each UAV receives local information suitable for decentralized action selection.

### 3. Action Design

The environment supports `gym-pybullet-drones` action modes. The waypoint environment defaults to:

- `ActionType.VEL`

The included waypoint demos use velocity-direction commands with a normalized speed term. Other action modes are available through the underlying aviary abstraction.

### 4. Reward Design

In the current implementation, each agent reward is composed of:

- positive reward for reaching a waypoint
- dense progress reward based on distance to the current waypoint
- collision penalty when drones come within the collision threshold
- efficiency penalty proportional to action magnitude
- constant time penalty per step

The current reward weights in `WaypointEnvironment` are:

- waypoint reward: `+10.0`
- progress reward: `+5.0 * clip(previous_distance - current_distance, -1, 1)`
- collision penalty: `-50.0`
- efficiency penalty: `-0.02 * ||action||`
- time penalty: `-0.01`

This can be summarized qualitatively as:

```text
reward = waypoint_completion_bonus
       + progress_term
       - collision_penalty
       - control_effort_penalty
       - time_penalty
```

## Learning Architecture

Main files:

- `src/agents/mappo/mappo_agent.py`
- `src/agents/mappo/actor_critic.py`
- `src/agents/mappo/replay_buffer.py`

The learning side follows a MAPPO-style design:

- decentralized actors operate on per-agent observations
- a centralized critic uses combined multi-agent information
- PPO-style clipped updates are used for policy optimization
- GAE is used for advantage estimation
- transitions are stored in a replay-style buffer for batch updates

This makes the repository suitable for discussing:

- multi-agent reinforcement learning
- centralized training with decentralized execution
- reward shaping in robotics tasks
- waypoint navigation under collision constraints

## Optional Safety Layer

Main file: `src/environments/safe_env.py`

The repository also contains a `SafeEnvironment` variant that adds safety-oriented logic and optional integration with `safe-control-gym`, including placeholders for:

- control barrier function filtering
- model predictive safety control
- disturbance injection
- safety-violation tracking

This part is optional and depends on additional packages beyond the basic demo setup.

## Compute Model

This distinction matters:

- PyBullet simulation is CPU-based.
- PyTorch model training and inference can use a GPU if a compatible PyTorch build is installed.

In the config, the agent device is set through:

```yaml
agent:
  device: "auto"  # or "cpu" / "cuda"
```

Practical note:

- setting `device: "cuda"` only affects the neural network side
- it does not move the PyBullet simulation itself onto the GPU
- AMD GPUs use the same `cuda` device string through ROCm-enabled PyTorch

## Installation

The original README install instructions were too optimistic. A safer setup is to use a local virtual environment.

### Recommended Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip "setuptools<81" wheel
python -m pip install gymnasium scipy pillow transforms3d pybullet
python -m pip install --no-deps https://github.com/utiasDSL/gym-pybullet-drones/archive/refs/heads/main.zip
```

If you want the learning stack as well, install PyTorch separately in the same environment:

```bash
python -m pip install torch
```

The repository also includes a broader `requirements.txt`, but `gym-pybullet-drones` may need to be installed from upstream source rather than directly from PyPI, depending on your environment.

### AMD GPU / ROCm Notes

For AMD GPUs, keep `agent.device: "auto"` or set `agent.device: "cuda"`. ROCm-enabled PyTorch still exposes the accelerator through `torch.cuda`.

Use the bundled diagnostic script first:

```bash
python scripts/check_gpu.py
```

If it reports `dev_kfd_access=permission-denied`, ROCm cannot open the kernel driver device. The usual fix is:

- add your user to the `render` and `video` groups
- log out and back in so the new groups become active in your session

If your username is already listed in those groups but the current shell still cannot see the GPU, your login session is stale. A temporary workaround is to launch commands under the `render` group:

```bash
sg render -c 'python scripts/train.py --config configs/default.yaml'
sg render -c 'python scripts/evaluate.py --config configs/default.yaml --model checkpoints/best_model.pth'
sg render -c 'python scripts/demo_policy.py --config configs/default.yaml --model checkpoints/best_model.pth --gui'
```

## Quick Start

### Runnable Entry Points

If `.venv/` exists, the scripts automatically re-exec into it, so the commands below work directly from the repository root:

```bash
python scripts/smoke_test.py
python scripts/demo_waypoints.py --gui
python scripts/train.py --config configs/default.yaml
python scripts/evaluate.py --config configs/default.yaml --model checkpoints/best_model.pth
python scripts/visualize_trajectories.py --trajectory results/trajectories/eval_best_episode.npz
python scripts/demo_policy.py --config configs/default.yaml --model checkpoints/best_model.pth --gui
```

## Configuration

The default configuration file is:

- `configs/default.yaml`

It is divided into:

- `environment`
- `agent`
- `training`
- `evaluation`
- `visualization`

Example:

```yaml
environment:
  type: "waypoint"
  num_agents: 3
  num_waypoints: 5
  collision_distance: 0.3
  max_episode_steps: 1000

agent:
  type: "mappo"
  hidden_dim: 256
  num_layers: 3
  lr_actor: 0.0003
  lr_critic: 0.001
  gamma: 0.99
  gae_lambda: 0.95
  device: "auto"
```

## Actual Project Structure

```text
MARL UAV Simulation/
├── CHANGELOG.md
├── README.md
├── VERSION
├── configs/
│   └── default.yaml
├── miscellaneous/
│   └── demo_constant_commands.py
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── visualize.py
├── src/
│   ├── agents/
│   ├── core/
│   ├── environments/
│   ├── evaluation/
│   ├── training/
│   ├── utils/
│   └── visualization/
└── tests/
```

## Key Files For Understanding The Project

If you are using this repository to understand or extend the project, these are the most informative files:

- `src/environments/waypoint_env.py`: task definition, observation logic, reward logic, termination conditions
- `src/agents/mappo/mappo_agent.py`: MAPPO agent implementation
- `src/agents/mappo/actor_critic.py`: actor and critic network definitions
- `src/agents/mappo/replay_buffer.py`: transition storage and GAE preparation
- `src/core/simulation.py`: episode execution loop
- `configs/default.yaml`: experiment-level parameters
- `miscellaneous/demo_constant_commands.py`: simplest runnable example

## Known Limitations

- The codebase mixes framework scaffolding with runnable components.
- The most reliable validated path is the direct environment demo.
- The simulation runs on CPU even when model training uses a GPU.
- Optional modules such as the safety environment require extra dependencies.
- Some configuration defaults and framework assumptions may need cleanup for large-scale experiments.

## Short Technical Summary

This repository implements a multi-agent UAV waypoint navigation problem in which several drones move through randomly generated waypoints in a bounded 3D environment. The simulation backend is `gym-pybullet-drones` on top of PyBullet. The learning component is a MAPPO-style multi-agent reinforcement learning setup with decentralized actors and a centralized critic. The reward function encourages waypoint completion and progress while penalizing collisions, control effort, and time. The repository also includes optional safety, evaluation, and visualization modules.

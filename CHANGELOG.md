# Changelog

## [2.2.2] - 2026-03-20

### Changed
- Bumped the project version from `2.2.1` to `2.2.2`
- Completed a public-release sweep across repository branding and metadata

## [2.2.1] - 2026-03-20

### Added
- Added evaluation-only training plots for checkpoint reward, success rate, and completion rate
- Added mid-training metrics/plot refresh so `results/train/metrics.csv` and the plot outputs update during a run
- Added configurable waypoint reward shaping in `default.yaml`, including a new `best_progress` reward term and a repeated-collision scaling factor

### Changed
- Retuned the default no-helper MAPPO setup toward exploratory pure PPO, including higher exploration, longer training, and reward shaping tuned for dense progress feedback
- Softened repeated collision punishment so prolonged contact no longer dominates the critic targets with extreme negative returns
- Extended training logs and saved metrics with `reward_best_progress` and printed evaluation summaries at checkpoint episodes

### Removed
- Removed disposable bytecode caches, the redundant latest checkpoint artifact, and an extra demo trajectory before committing the reproducible results bundle

## [2.2.0] - 2026-03-14

### Added
- Added configurable heuristic-guidance strengths for training and evaluation in the MAPPO agent config

### Changed
- Bumped the project version from `2.1.1` to `2.2.0`
- Updated the default experiment to use the current maintained settings, including `max_episode_steps: 1400`, disabled curriculum, disabled heuristic warmstart, and stronger action guidance
- Rewrote `README.md` to document the clean runtime-artifact workflow, current scripts, configuration, environment design, and training outputs

### Removed
- Removed the legacy constant-command demo under `miscellaneous/`
- Cleaned generated runtime artifacts from the repository workspace and ignored temporary stability outputs

## [2.1.1] - 2026-03-14

### Added
- Added `scripts/check_gpu.py` to diagnose CUDA/ROCm visibility, device-node access, and stale Unix group sessions
- Added best-checkpoint metadata and logged evaluation average return during periodic training evaluation

### Changed
- Bumped the project version from `2.1.0` to `2.1.1`
- Aligned package/config metadata around the current defaults, including `device: "auto"` and the 300-episode training schedule
- Made best-checkpoint selection use deterministic evaluation success, completion rate, and average episode return without overwriting on ties

### Fixed
- Hardened PPO updates against NaN/Inf batches and oversized KL jumps
- Improved waypoint sampling, progress shaping, and deterministic action guidance for the cooperative waypoint task

## [2.1.0] - 2026-03-14

### Added
- Initialized a local Git repository layout with ignore rules for virtualenvs, generated results, checkpoints, and caches

### Changed
- Bumped the project version from `2.0.0` to `2.1.0`

## [2.0.0] - 2026-03-14

### Added
- Runnable MAPPO waypoint pipeline from environment reset/step through training, evaluation, plotting, checkpointing, and demos
- Cooperative waypoint environment metrics and trajectory exports for reproducible plots and tables
- Smoke test, heuristic demo, policy demo, and trajectory visualization scripts
- Result layout with saved CSV, JSON, plots, checkpoints, and `.npz` trajectory artifacts

### Changed
- Rebuilt `WaypointEnvironment` around a consistent `gym-pybullet-drones` action/observation interface with team rewards, collision accounting, seeded resets, and waypoint progress bookkeeping
- Replaced the broken MAPPO PPO math with a scalar centralized critic, stored-action log-prob evaluation, scalar GAE returns, and shape checks
- Updated the default configuration, version metadata, and script entrypoints for the new end-to-end path

## [1.0.1] - 2026-03-14

### Fixed
- Removed an unused demo dependency that unnecessarily pulled in the training stack
- Added repository root path setup so the demo script can be run directly from `miscellaneous/`
- Made top-level package imports more tolerant of missing optional dependencies
- Made `SafeEnvironment` an optional import so waypoint demos do not fail when `torch` is absent

### Changed
- Rewrote `README.md` so it matches the current repository structure, verified demo path, installation flow, and implementation details

## [1.0.0] - 2026-02-07

### Added
- Initial commit
- Multi-agent UAV waypoint navigation environment
- Base environment and agent classes
- MAPPO implementation for multi-agent reinforcement learning
- WaypointEnvironment with PyBullet physics simulation
- Demo script for live visualization with constant commands
- Project structure with src/, configs/, examples/, and tests/ directories
- Requirements and setup configuration

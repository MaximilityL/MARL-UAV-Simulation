# Changelog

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

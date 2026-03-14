#!/usr/bin/env python3
"""Heuristic waypoint demo for validating the environment and GUI rendering."""

from __future__ import annotations

import argparse

from _common import bootstrap_project

bootstrap_project()

from src.training.mappo_runner import demo_heuristic_policy
from src.utils.config import load_config, validate_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the heuristic waypoint demo")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Configuration file")
    parser.add_argument("--gui", action="store_true", help="Use the PyBullet GUI")
    parser.add_argument("--episodes", type=int, default=1, help="Number of demo episodes")
    parser.add_argument("--console-interval", type=int, default=15, help="Console logging interval in steps")
    args = parser.parse_args()

    config = load_config(args.config)
    config.environment.gui = args.gui
    validate_config(config)

    metrics = demo_heuristic_policy(
        config=config,
        gui=args.gui,
        num_episodes=args.episodes,
        console_interval=args.console_interval,
    )
    print(f"heuristic_success={metrics.get('success', 0)}")
    print(f"heuristic_completion_rate={metrics.get('completion_rate', 0.0):.3f}")
    print(f"heuristic_collisions={metrics.get('collision_count', 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

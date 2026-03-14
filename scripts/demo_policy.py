#!/usr/bin/env python3
"""Run a saved MAPPO policy in the waypoint environment."""

from __future__ import annotations

import argparse

from _common import bootstrap_project

bootstrap_project()

from src.training.mappo_runner import demo_trained_policy
from src.utils.config import load_config, validate_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a trained MAPPO waypoint policy")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Configuration file")
    parser.add_argument("--model", type=str, required=True, help="Checkpoint to load")
    parser.add_argument("--gui", action="store_true", help="Use the PyBullet GUI")
    parser.add_argument("--console-interval", type=int, default=15, help="Console logging interval in steps")
    args = parser.parse_args()

    config = load_config(args.config)
    config.environment.gui = args.gui
    validate_config(config)

    metrics = demo_trained_policy(
        config=config,
        model_path=args.model,
        gui=args.gui,
        console_interval=args.console_interval,
    )
    print(f"policy_success={metrics.get('success', 0)}")
    print(f"policy_completion_rate={metrics.get('completion_rate', 0.0):.3f}")
    print(f"policy_collisions={metrics.get('collision_count', 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

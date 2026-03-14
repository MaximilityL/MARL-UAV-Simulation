#!/usr/bin/env python3
"""Compatibility wrapper for offline visualization artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import bootstrap_project

bootstrap_project()

from src.visualization.artifact_plots import (
    load_trajectory_file,
    plot_training_curves,
    plot_trajectory_views,
    save_trajectory_animation,
)
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize saved training or trajectory artifacts")
    parser.add_argument("--trajectory", type=str, help="Trajectory `.npz` file to visualize")
    parser.add_argument("--results-dir", type=str, default="results", help="Root results directory")
    parser.add_argument("--video", action="store_true", help="Also save an MP4 replay for the trajectory")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if args.trajectory:
        trajectory_data = load_trajectory_file(args.trajectory)
        path_3d, path_xy = plot_trajectory_views(trajectory_data, results_dir / "plots", prefix="trajectories")
        print(f"trajectory_plot_3d={path_3d}")
        print(f"trajectory_plot_xy={path_xy}")
        if args.video:
            video_path = save_trajectory_animation(trajectory_data, results_dir / "videos" / "eval_episode.mp4")
            print(f"trajectory_video={video_path}")
        return 0

    metrics_path = results_dir / "train" / "metrics.csv"
    if metrics_path.exists():
        metrics_df = pd.read_csv(metrics_path)
        plot_training_curves(metrics_df, results_dir / "plots")
        print(f"training_plots_refreshed={results_dir / 'plots'}")
        return 0

    raise FileNotFoundError(
        "No trajectory supplied and no training metrics found under results/train/metrics.csv"
    )


if __name__ == "__main__":
    raise SystemExit(main())

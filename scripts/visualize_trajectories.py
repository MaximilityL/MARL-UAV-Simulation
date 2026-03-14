#!/usr/bin/env python3
"""Offline visualization for saved trajectory artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import bootstrap_project

bootstrap_project()

from src.visualization.artifact_plots import (
    load_trajectory_file,
    plot_trajectory_views,
    save_trajectory_animation,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize a saved trajectory `.npz` file")
    parser.add_argument("--trajectory", type=str, required=True, help="Path to the saved trajectory `.npz` file")
    parser.add_argument("--output-dir", type=str, help="Directory to store generated plots")
    parser.add_argument("--video", action="store_true", help="Also save an MP4 replay")
    parser.add_argument("--fps", type=int, default=10, help="Replay frame rate for saved video")
    args = parser.parse_args()

    trajectory_path = Path(args.trajectory)
    trajectory_data = load_trajectory_file(trajectory_path)

    default_output = trajectory_path.parents[1] / "plots" if len(trajectory_path.parents) >= 2 else Path("results/plots")
    output_dir = Path(args.output_dir) if args.output_dir else default_output
    path_3d, path_xy = plot_trajectory_views(trajectory_data, output_dir, prefix="trajectories")
    print(f"trajectory_plot_3d={path_3d}")
    print(f"trajectory_plot_xy={path_xy}")

    if args.video:
        video_path = save_trajectory_animation(
            trajectory_data,
            output_dir.parent / "videos" / "eval_episode.mp4",
            fps=args.fps,
        )
        print(f"trajectory_video={video_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

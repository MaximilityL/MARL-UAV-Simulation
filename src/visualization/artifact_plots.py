"""Plotting helpers for MAPPO waypoint training and evaluation artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import imageio.v2 as imageio
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


AGENT_COLORS = ["#0F4C5C", "#E36414", "#6B8E23", "#8F3985", "#D90429", "#118AB2"]


def moving_average(values: Iterable[float], window: int) -> np.ndarray:
    """Compute a simple moving average while preserving array length."""
    array = np.asarray(list(values), dtype=np.float32)
    if array.size == 0:
        return array
    window = max(1, min(int(window), array.size))
    series = pd.Series(array)
    return series.rolling(window=window, min_periods=1).mean().to_numpy(dtype=np.float32)


def plot_metric_curve(
    episodes: np.ndarray,
    values: np.ndarray,
    window: int,
    ylabel: str,
    title: str,
    save_path: str | Path,
    color: str,
    marker: str | None = None,
) -> None:
    """Save a single scalar metric curve with a moving average."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        episodes,
        values,
        color=color,
        alpha=0.35,
        linewidth=1.2,
        label="Raw",
        marker=marker,
        markersize=4 if marker else None,
    )
    ax.plot(episodes, moving_average(values, window), color=color, linewidth=2.2, label=f"Moving avg ({window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(metrics_df: pd.DataFrame, output_dir: str | Path, window: int = 10) -> None:
    """Create the standard training plots for saved metrics."""
    if metrics_df.empty:
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes = metrics_df["episode"].to_numpy(dtype=np.int32)

    curve_specs = [
        ("episode_return", "Team Return", "Training Reward Curve", output_dir / "reward_curve.png", "#0F4C5C"),
        ("success", "Success", "Success Rate", output_dir / "success_rate.png", "#2A9D8F"),
        ("collision_count", "Collisions", "Collision Count", output_dir / "collision_rate.png", "#C1121F"),
        ("completion_rate", "Completion Rate", "Waypoint Completion Rate", output_dir / "completion_rate.png", "#E36414"),
    ]
    for column, ylabel, title, path, color in curve_specs:
        if column in metrics_df:
            plot_metric_curve(
                episodes=episodes,
                values=metrics_df[column].to_numpy(dtype=np.float32),
                window=window,
                ylabel=ylabel,
                title=title,
                save_path=path,
                color=color,
            )

    eval_curve_specs = [
        (
            "eval_avg_episode_return",
            "Eval Return",
            "Evaluation Reward Curve",
            output_dir / "eval_reward_curve.png",
            "#264653",
        ),
        (
            "eval_success_rate",
            "Eval Success Rate",
            "Evaluation Success Rate",
            output_dir / "eval_success_rate.png",
            "#2A9D8F",
        ),
        (
            "eval_completion_rate",
            "Eval Completion Rate",
            "Evaluation Completion Rate",
            output_dir / "eval_completion_rate.png",
            "#E76F51",
        ),
    ]
    eval_window = max(1, min(5, len(metrics_df)))
    for column, ylabel, title, path, color in eval_curve_specs:
        if column not in metrics_df:
            continue
        values = pd.to_numeric(metrics_df[column], errors="coerce")
        valid = values.notna()
        if not valid.any():
            continue
        plot_metric_curve(
            episodes=metrics_df.loc[valid, "episode"].to_numpy(dtype=np.int32),
            values=values.loc[valid].to_numpy(dtype=np.float32),
            window=eval_window,
            ylabel=ylabel,
            title=title,
            save_path=path,
            color=color,
            marker="o",
        )


def _collision_points(trajectory_data: Dict[str, np.ndarray]) -> np.ndarray:
    """Map collision events onto world coordinates."""
    events = trajectory_data.get("collision_events")
    positions = trajectory_data["positions"]
    points = []
    if events is None:
        return np.zeros((0, 3), dtype=np.float32)
    for event in events:
        if not isinstance(event, dict):
            continue
        step = int(event.get("step", 0))
        agent_i = int(event.get("agent_i", 0))
        agent_j = int(event.get("agent_j", 0))
        step = max(0, min(step, len(positions) - 1))
        midpoint = (positions[step, agent_i] + positions[step, agent_j]) / 2.0
        points.append(midpoint)
    if not points:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(points, dtype=np.float32)


def _prepare_trajectory_axes(title: str, is_3d: bool):
    """Create a styled matplotlib axis for trajectory visualization."""
    if is_3d:
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_zlabel("Z (m)")
    else:
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    return fig, ax


def plot_trajectory_views(
    trajectory_data: Dict[str, np.ndarray],
    output_dir: str | Path,
    prefix: str = "trajectory",
) -> Tuple[Path, Path]:
    """Create 3D and XY trajectory plots for a saved episode."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    positions = np.asarray(trajectory_data["positions"], dtype=np.float32)
    waypoints = np.asarray(trajectory_data["waypoints"], dtype=np.float32)
    num_agents = positions.shape[1]
    collision_points = _collision_points(trajectory_data)

    fig3d, ax3d = _prepare_trajectory_axes("Agent Trajectories (3D)", is_3d=True)
    fig2d, ax2d = _prepare_trajectory_axes("Agent Trajectories (XY)", is_3d=False)

    for agent_id in range(num_agents):
        color = AGENT_COLORS[agent_id % len(AGENT_COLORS)]
        path = positions[:, agent_id, :]
        label = f"Agent {agent_id + 1}"
        ax3d.plot(path[:, 0], path[:, 1], path[:, 2], color=color, linewidth=2.0, label=label)
        ax3d.scatter(path[0, 0], path[0, 1], path[0, 2], color=color, marker="o", s=50)
        ax3d.scatter(path[-1, 0], path[-1, 1], path[-1, 2], color=color, marker="s", s=60)

        ax2d.plot(path[:, 0], path[:, 1], color=color, linewidth=2.0, label=label)
        ax2d.scatter(path[0, 0], path[0, 1], color=color, marker="o", s=50)
        ax2d.scatter(path[-1, 0], path[-1, 1], color=color, marker="s", s=60)

    ax3d.scatter(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2], marker="*", s=160, c="#F4A261", label="Waypoints")
    ax2d.scatter(waypoints[:, 0], waypoints[:, 1], marker="*", s=160, c="#F4A261", label="Waypoints")

    for waypoint_id, waypoint in enumerate(waypoints):
        ax2d.annotate(f"W{waypoint_id}", (waypoint[0], waypoint[1]), textcoords="offset points", xytext=(5, 5))
        ax3d.text(waypoint[0], waypoint[1], waypoint[2] + 0.03, f"W{waypoint_id}", fontsize=8)

    if len(collision_points) > 0:
        ax3d.scatter(
            collision_points[:, 0],
            collision_points[:, 1],
            collision_points[:, 2],
            marker="x",
            s=60,
            c="#D90429",
            label="Collisions",
        )
        ax2d.scatter(
            collision_points[:, 0],
            collision_points[:, 1],
            marker="x",
            s=60,
            c="#D90429",
            label="Collisions",
        )

    ax3d.legend(loc="best")
    ax2d.legend(loc="best")
    fig3d.tight_layout()
    fig2d.tight_layout()

    path_3d = output_dir / f"{prefix}_3d.png"
    path_xy = output_dir / f"{prefix}_xy.png"
    fig3d.savefig(path_3d, dpi=200, bbox_inches="tight")
    fig2d.savefig(path_xy, dpi=200, bbox_inches="tight")
    plt.close(fig3d)
    plt.close(fig2d)
    return path_3d, path_xy


def save_trajectory_animation(
    trajectory_data: Dict[str, np.ndarray],
    output_path: str | Path,
    fps: int = 10,
) -> Path:
    """Render a lightweight MP4 or GIF animation from saved trajectory data."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    positions = np.asarray(trajectory_data["positions"], dtype=np.float32)
    waypoints = np.asarray(trajectory_data["waypoints"], dtype=np.float32)
    num_agents = positions.shape[1]

    x_min = min(np.min(positions[:, :, 0]), np.min(waypoints[:, 0])) - 0.2
    x_max = max(np.max(positions[:, :, 0]), np.max(waypoints[:, 0])) + 0.2
    y_min = min(np.min(positions[:, :, 1]), np.min(waypoints[:, 1])) - 0.2
    y_max = max(np.max(positions[:, :, 1]), np.max(waypoints[:, 1])) + 0.2

    with imageio.get_writer(output_path, fps=fps) as writer:
        for step in range(len(positions)):
            fig, ax = plt.subplots(figsize=(6.5, 6.0))
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_title(f"Trajectory Replay Step {step}")
            ax.grid(True, alpha=0.25)
            ax.scatter(waypoints[:, 0], waypoints[:, 1], marker="*", s=130, c="#F4A261", label="Waypoints")

            for agent_id in range(num_agents):
                color = AGENT_COLORS[agent_id % len(AGENT_COLORS)]
                path = positions[: step + 1, agent_id, :]
                ax.plot(path[:, 0], path[:, 1], color=color, linewidth=2.0, label=f"Agent {agent_id + 1}")
                ax.scatter(path[-1, 0], path[-1, 1], color=color, s=50)

            ax.legend(loc="upper right")
            fig.tight_layout()
            fig.canvas.draw()
            frame = np.asarray(fig.canvas.buffer_rgba())
            writer.append_data(frame)
            plt.close(fig)

    return output_path


def load_trajectory_file(path: str | Path) -> Dict[str, np.ndarray]:
    """Load a saved `.npz` trajectory artifact."""
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}

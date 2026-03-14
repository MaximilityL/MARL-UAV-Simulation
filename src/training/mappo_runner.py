"""Runnable MAPPO training, evaluation, and demo utilities."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from ..agents import HeuristicAgent, MAPPOAgent
from ..environments import WaypointEnvironment
from ..utils.config import Config, save_config
from ..visualization.artifact_plots import (
    plot_training_curves,
    plot_trajectory_views,
    save_trajectory_animation,
)


def _to_serializable(value):
    """Convert numpy-heavy payloads into JSON-friendly objects."""
    if isinstance(value, dict):
        return {key: _to_serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_serializable(item) for item in value]
    if isinstance(value, tuple):
        return [_to_serializable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def save_json(path: str | Path, payload: Dict) -> Path:
    """Write a JSON artifact with consistent formatting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(_to_serializable(payload), file, indent=2)
    return path


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_output_layout(config: Config) -> Dict[str, Path]:
    """Create the output directory structure for saved results and artifacts."""
    results_root = Path(config.training.results_dir)
    layout = {
        "results_root": results_root,
        "train": results_root / "train",
        "eval": results_root / "eval",
        "trajectories": results_root / "trajectories",
        "plots": results_root / "plots",
        "videos": results_root / "videos",
        "logs": Path(config.training.log_dir),
        "checkpoints": Path(config.training.checkpoint_dir),
    }
    for directory in layout.values():
        directory.mkdir(parents=True, exist_ok=True)
    return layout


def create_environment(config: Config, gui: Optional[bool] = None, seed: Optional[int] = None) -> WaypointEnvironment:
    """Instantiate the cooperative waypoint environment from config."""
    env_cfg = config.environment
    actual_seed = env_cfg.seed if seed is None else seed
    return WaypointEnvironment(
        num_agents=env_cfg.num_agents,
        num_waypoints=env_cfg.num_waypoints,
        waypoint_radius=env_cfg.waypoint_radius,
        collision_distance=env_cfg.collision_distance,
        max_episode_steps=env_cfg.max_episode_steps,
        obs=env_cfg.observation_type,
        act=env_cfg.action_type,
        gui=env_cfg.gui if gui is None else gui,
        pyb_freq=env_cfg.pyb_freq,
        ctrl_freq=env_cfg.ctrl_freq,
        workspace_bounds=tuple(tuple(bound) for bound in env_cfg.workspace_bounds),
        seed=actual_seed,
        initial_spacing=env_cfg.initial_spacing,
        show_waypoint_markers=env_cfg.show_waypoint_markers,
    )


def create_agent(config: Config, env: WaypointEnvironment, override_type: Optional[str] = None):
    """Instantiate an agent while making observation/action mismatches explicit."""
    if config.agent.obs_dim != env.local_obs_dim:
        print(
            f"[INFO] Overriding config.agent.obs_dim={config.agent.obs_dim} "
            f"with environment obs_dim={env.local_obs_dim}"
        )
        config.agent.obs_dim = env.local_obs_dim
    if config.agent.action_dim != env.action_dim:
        print(
            f"[INFO] Overriding config.agent.action_dim={config.agent.action_dim} "
            f"with environment action_dim={env.action_dim}"
        )
        config.agent.action_dim = env.action_dim

    agent_type = (override_type or config.agent.type).lower()
    if agent_type == "heuristic":
        return HeuristicAgent(
            obs_dim=env.local_obs_dim,
            action_dim=env.action_dim,
            num_agents=env.num_agents,
            device=config.agent.device,
        )
    if agent_type != "mappo":
        raise ValueError(f"Unsupported agent type: {agent_type}")

    return MAPPOAgent(
        obs_dim=env.local_obs_dim,
        action_dim=env.action_dim,
        num_agents=env.num_agents,
        hidden_dim=config.agent.hidden_dim,
        num_layers=config.agent.num_layers,
        lr_actor=config.agent.lr_actor,
        lr_critic=config.agent.lr_critic,
        gamma=config.agent.gamma,
        gae_lambda=config.agent.gae_lambda,
        clip_epsilon=config.agent.clip_epsilon,
        entropy_coef=config.agent.entropy_coef,
        value_coef=config.agent.value_coef,
        max_grad_norm=config.agent.max_grad_norm,
        buffer_capacity=config.agent.buffer_capacity,
        ppo_epochs=config.agent.ppo_epochs,
        mini_batch_size=config.agent.mini_batch_size,
        rollout_episodes=config.agent.rollout_episodes,
        action_std_init=config.agent.action_std_init,
        device=config.agent.device,
    )


def save_trajectory(path: str | Path, trajectory_data: Dict[str, np.ndarray]) -> Path:
    """Persist a trajectory artifact as a compressed `.npz`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **trajectory_data)
    return path


def compute_path_lengths(positions: np.ndarray) -> np.ndarray:
    """Compute path length per agent from position history."""
    if positions.shape[0] <= 1:
        return np.zeros(positions.shape[1], dtype=np.float32)
    deltas = np.diff(positions, axis=0)
    return np.sum(np.linalg.norm(deltas, axis=2), axis=0).astype(np.float32)


def compute_min_inter_agent_distance(positions: np.ndarray) -> float:
    """Find the minimum pairwise inter-agent distance over an episode."""
    if positions.shape[1] < 2:
        return 0.0
    min_distance = np.inf
    for step in range(positions.shape[0]):
        for agent_i in range(positions.shape[1]):
            for agent_j in range(agent_i + 1, positions.shape[1]):
                min_distance = min(
                    min_distance,
                    float(np.linalg.norm(positions[step, agent_i] - positions[step, agent_j])),
                )
    return 0.0 if not np.isfinite(min_distance) else float(min_distance)


def summarize_episode(
    trajectory_data: Dict[str, np.ndarray],
    episode_return: float,
    episode_length: int,
    final_info: Dict,
) -> Dict[str, float]:
    """Compute episode-level metrics used by train/eval scripts."""
    positions = np.asarray(trajectory_data["positions"], dtype=np.float32)
    path_lengths = compute_path_lengths(positions)
    metrics = {
        "episode_return": float(episode_return),
        "episode_length": int(episode_length),
        "success": int(bool(final_info.get("success", False))),
        "completion_rate": float(final_info.get("completion_rate", 0.0)),
        "collision_count": int(final_info.get("cumulative_collisions", 0)),
        "collision_episode": int(final_info.get("cumulative_collisions", 0) > 0),
        "num_waypoint_visits": int(np.sum(trajectory_data["waypoints_visited"])),
        "avg_path_length": float(np.mean(path_lengths)) if len(path_lengths) > 0 else 0.0,
        "avg_min_inter_agent_distance": compute_min_inter_agent_distance(positions),
        "reward_waypoint": float(np.sum(trajectory_data["reward_waypoint"])),
        "reward_progress": float(np.sum(trajectory_data["reward_progress"])),
        "reward_collision": float(np.sum(trajectory_data["reward_collision"])),
        "reward_effort": float(np.sum(trajectory_data["reward_effort"])),
        "reward_time": float(np.sum(trajectory_data["reward_time"])),
    }
    for agent_id, path_length in enumerate(path_lengths):
        metrics[f"path_length_agent_{agent_id + 1}"] = float(path_length)
    return metrics


def run_episode(
    env: WaypointEnvironment,
    agent,
    episode_seed: int,
    deterministic: bool,
    store_transition: bool,
    realtime: bool = False,
    console_interval: int = 0,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Roll out one episode and optionally store transitions for training."""
    obs, _ = env.reset(seed=episode_seed)
    episode_return = 0.0
    episode_length = 0
    terminated = False
    truncated = False
    final_info: Dict = {}

    if deterministic:
        agent.eval()
    else:
        agent.train()

    while not (terminated or truncated):
        action = agent.select_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)

        if store_transition:
            agent.store_transition(
                obs=obs,
                action=action,
                reward=float(reward),
                next_obs=next_obs,
                done=terminated or truncated,
                info={"terminated": terminated, "truncated": truncated},
            )

        episode_return += float(reward)
        episode_length += 1
        final_info = info
        obs = next_obs

        if console_interval > 0 and (
            episode_length == 1 or episode_length % console_interval == 0 or terminated or truncated
        ):
            print(
                f"step={episode_length:03d} "
                f"return={episode_return:8.3f} "
                f"completion={info.get('completion_rate', 0.0):.2f} "
                f"collisions={info.get('cumulative_collisions', 0)} "
                f"targets={info.get('current_waypoints', [])}"
            )
        if realtime:
            time.sleep(1.0 / max(1, env.ctrl_freq))

    trajectory_data = env.get_episode_data()
    episode_metrics = summarize_episode(
        trajectory_data=trajectory_data,
        episode_return=episode_return,
        episode_length=episode_length,
        final_info=final_info,
    )
    return episode_metrics, trajectory_data


def summarize_evaluation(episode_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate evaluation metrics across episodes."""
    df = pd.DataFrame(episode_metrics)
    if df.empty:
        return {}

    summary = {
        "num_episodes": int(len(df)),
        "success_rate": float(df["success"].mean()),
        "collision_episode_rate": float(df["collision_episode"].mean()),
        "avg_collisions_per_episode": float(df["collision_count"].mean()),
        "avg_episode_return": float(df["episode_return"].mean()),
        "std_episode_return": float(df["episode_return"].std(ddof=0)),
        "avg_completion_rate": float(df["completion_rate"].mean()),
        "avg_episode_length": float(df["episode_length"].mean()),
        "avg_waypoint_visits": float(df["num_waypoint_visits"].mean()),
        "avg_path_length_per_agent": float(df["avg_path_length"].mean()),
        "avg_min_inter_agent_distance": float(df["avg_min_inter_agent_distance"].mean()),
        "best_completion_rate": float(df["completion_rate"].max()),
        "best_episode_return": float(df["episode_return"].max()),
    }
    return summary


def evaluate_agent(
    config: Config,
    model_path: Optional[str] = None,
    num_episodes: Optional[int] = None,
    output_layout: Optional[Dict[str, Path]] = None,
    render: Optional[bool] = None,
    deterministic: Optional[bool] = None,
    save_outputs: bool = True,
    save_video: Optional[bool] = None,
) -> Dict[str, float]:
    """Run deterministic evaluation and save reusable analysis artifacts."""
    layout = output_layout or build_output_layout(config)
    eval_episodes = config.evaluation.num_episodes if num_episodes is None else int(num_episodes)
    render_gui = config.evaluation.render if render is None else bool(render)
    deterministic = config.evaluation.deterministic if deterministic is None else bool(deterministic)
    save_video = config.evaluation.save_video if save_video is None else bool(save_video)

    env = create_environment(config, gui=render_gui, seed=config.environment.seed + 10_000)
    agent = create_agent(config, env)
    if model_path:
        agent.load(model_path)

    episode_metrics: List[Dict[str, float]] = []
    best_score = (-1.0, -1.0, -float("inf"))
    best_trajectory: Optional[Dict[str, np.ndarray]] = None

    try:
        for episode_idx in range(eval_episodes):
            metrics, trajectory = run_episode(
                env=env,
                agent=agent,
                episode_seed=config.environment.seed + 10_000 + episode_idx,
                deterministic=deterministic,
                store_transition=False,
                realtime=render_gui,
            )
            metrics["episode"] = episode_idx + 1
            episode_metrics.append(metrics)
            score = (
                metrics["success"],
                metrics["completion_rate"],
                metrics["episode_return"],
            )
            if score > best_score:
                best_score = score
                best_trajectory = trajectory
    finally:
        env.close()

    summary = summarize_evaluation(episode_metrics)
    if save_outputs:
        episode_df = pd.DataFrame(episode_metrics)
        episode_df.to_csv(layout["eval"] / "episode_metrics.csv", index=False)
        save_json(layout["eval"] / "metrics.json", summary)

        if best_trajectory is not None:
            trajectory_path = save_trajectory(
                layout["trajectories"] / "eval_best_episode.npz",
                best_trajectory,
            )
            plot_trajectory_views(best_trajectory, layout["plots"], prefix="trajectories")
            if save_video:
                save_trajectory_animation(
                    best_trajectory,
                    layout["videos"] / "eval_episode.mp4",
                    fps=config.visualization.video_fps,
                )
            summary["best_trajectory_path"] = str(trajectory_path)
            save_json(layout["eval"] / "metrics.json", summary)

    return summary


def train_agent(
    config: Config,
    resume: Optional[str] = None,
    num_episodes: Optional[int] = None,
) -> Dict[str, float]:
    """Train MAPPO, checkpoint models, and save logs, plots, and evaluation results."""
    set_global_seeds(config.environment.seed)
    layout = build_output_layout(config)

    env = create_environment(config, gui=False, seed=config.environment.seed)
    agent = create_agent(config, env)
    if resume:
        agent.load(resume)

    save_config(config, layout["train"] / "config.yaml")
    save_json(layout["train"] / "config.json", config.to_dict())

    train_records: List[Dict[str, float]] = []
    best_train_score = (-1.0, -1.0, -float("inf"))
    best_eval_score = (-1.0, -1.0)
    best_model_path = layout["checkpoints"] / "best_model.pth"
    latest_model_path = layout["checkpoints"] / "latest.pth"
    train_example_saved = False

    total_episodes = config.training.num_episodes if num_episodes is None else int(num_episodes)
    start_time = time.time()

    try:
        for episode_idx in range(total_episodes):
            metrics, trajectory = run_episode(
                env=env,
                agent=agent,
                episode_seed=config.environment.seed + episode_idx,
                deterministic=False,
                store_transition=True,
            )
            update_metrics = agent.update()
            elapsed = time.time() - start_time

            record = {
                "episode": episode_idx + 1,
                "episode_return": metrics["episode_return"],
                "success": metrics["success"],
                "completion_rate": metrics["completion_rate"],
                "collision_count": metrics["collision_count"],
                "episode_length": metrics["episode_length"],
                "num_waypoint_visits": metrics["num_waypoint_visits"],
                "avg_path_length": metrics["avg_path_length"],
                "min_inter_agent_distance": metrics["avg_min_inter_agent_distance"],
                "actor_loss": update_metrics.get("actor_loss", 0.0),
                "critic_loss": update_metrics.get("critic_loss", 0.0),
                "entropy": update_metrics.get("entropy", 0.0),
                "approx_kl": update_metrics.get("approx_kl", 0.0),
                "wall_clock_time": elapsed,
            }
            train_records.append(record)
            agent.log_episode_reward(metrics["episode_return"])

            train_score = (
                metrics["success"],
                metrics["completion_rate"],
                metrics["episode_return"],
            )
            if train_score > best_train_score:
                best_train_score = train_score
                save_trajectory(layout["trajectories"] / "train_example_episode.npz", trajectory)
                train_example_saved = True

            if (episode_idx + 1) % config.training.save_interval == 0 or episode_idx + 1 == total_episodes:
                agent.save(str(latest_model_path))

            if (episode_idx + 1) % config.training.eval_interval == 0 or episode_idx + 1 == total_episodes:
                agent.save(str(latest_model_path))
                eval_summary = evaluate_agent(
                    config=config,
                    model_path=str(latest_model_path),
                    num_episodes=config.training.eval_episodes,
                    output_layout=layout,
                    render=False,
                    deterministic=True,
                    save_outputs=False,
                    save_video=False,
                )
                record["eval_success_rate"] = eval_summary.get("success_rate", 0.0)
                record["eval_completion_rate"] = eval_summary.get("avg_completion_rate", 0.0)
                score = (
                    eval_summary.get("success_rate", 0.0),
                    eval_summary.get("avg_completion_rate", 0.0),
                )
                if score >= best_eval_score:
                    best_eval_score = score
                    agent.save(str(best_model_path))

            print(
                f"episode={episode_idx + 1:04d} "
                f"return={record['episode_return']:8.3f} "
                f"success={record['success']} "
                f"completion={record['completion_rate']:.2f} "
                f"collisions={record['collision_count']:3d} "
                f"actor_loss={record['actor_loss']:+.4f} "
                f"critic_loss={record['critic_loss']:+.4f}"
            )
    finally:
        env.close()

    train_df = pd.DataFrame(train_records)
    if not train_df.empty:
        train_df["moving_average_return"] = (
            train_df["episode_return"]
            .rolling(window=config.training.moving_average_window, min_periods=1)
            .mean()
        )
    train_df.to_csv(layout["train"] / "metrics.csv", index=False)
    plot_training_curves(
        metrics_df=train_df,
        output_dir=layout["plots"],
        window=config.training.moving_average_window,
    )

    if not train_example_saved and len(train_records) > 0:
        # The trajectory file is still required even if all episodes were weak.
        fallback_env = create_environment(config, gui=False, seed=config.environment.seed + 99_000)
        fallback_agent = create_agent(config, fallback_env)
        if latest_model_path.exists():
            fallback_agent.load(str(latest_model_path))
        try:
            _, fallback_trajectory = run_episode(
                env=fallback_env,
                agent=fallback_agent,
                episode_seed=config.environment.seed + 99_000,
                deterministic=True,
                store_transition=False,
            )
            save_trajectory(layout["trajectories"] / "train_example_episode.npz", fallback_trajectory)
        finally:
            fallback_env.close()

    if not best_model_path.exists() and latest_model_path.exists():
        latest_model_path.replace(best_model_path)
        agent.save(str(latest_model_path))

    summary = {
        "num_episodes": int(len(train_records)),
        "avg_episode_return": float(train_df["episode_return"].mean()) if not train_df.empty else 0.0,
        "best_episode_return": float(train_df["episode_return"].max()) if not train_df.empty else 0.0,
        "success_rate": float(train_df["success"].mean()) if not train_df.empty else 0.0,
        "avg_completion_rate": float(train_df["completion_rate"].mean()) if not train_df.empty else 0.0,
        "avg_collisions_per_episode": float(train_df["collision_count"].mean()) if not train_df.empty else 0.0,
        "best_model_path": str(best_model_path),
        "latest_model_path": str(latest_model_path),
        "wall_clock_time": float(time.time() - start_time),
    }
    save_json(layout["train"] / "summary.json", summary)

    evaluation_summary = evaluate_agent(
        config=config,
        model_path=str(best_model_path if best_model_path.exists() else latest_model_path),
        num_episodes=config.evaluation.num_episodes,
        output_layout=layout,
        render=False,
        deterministic=True,
        save_outputs=True,
        save_video=config.evaluation.save_video,
    )
    summary["evaluation"] = evaluation_summary
    save_json(layout["train"] / "summary.json", summary)
    return summary


def demo_heuristic_policy(
    config: Config,
    gui: bool,
    num_episodes: int = 1,
    console_interval: int = 15,
) -> Dict[str, float]:
    """Run the waypoint environment with the heuristic baseline controller."""
    env = create_environment(config, gui=gui, seed=config.environment.seed + 20_000)
    agent = create_agent(config, env, override_type="heuristic")
    best_metrics = {}

    try:
        for episode_idx in range(num_episodes):
            print(f"heuristic episode {episode_idx + 1}/{num_episodes}")
            metrics, trajectory = run_episode(
                env=env,
                agent=agent,
                episode_seed=config.environment.seed + 20_000 + episode_idx,
                deterministic=True,
                store_transition=False,
                realtime=gui,
                console_interval=console_interval,
            )
            best_metrics = metrics
            print(
                f"heuristic_return={metrics['episode_return']:.3f} "
                f"success={metrics['success']} "
                f"completion={metrics['completion_rate']:.2f} "
                f"collisions={metrics['collision_count']}"
            )
    finally:
        env.close()
    return best_metrics


def demo_trained_policy(
    config: Config,
    model_path: str,
    gui: bool,
    console_interval: int = 15,
) -> Dict[str, float]:
    """Run a saved MAPPO policy in the simulator."""
    env = create_environment(config, gui=gui, seed=config.environment.seed + 30_000)
    agent = create_agent(config, env)
    agent.load(model_path)

    try:
        metrics, trajectory = run_episode(
            env=env,
            agent=agent,
            episode_seed=config.environment.seed + 30_000,
            deterministic=True,
            store_transition=False,
            realtime=gui,
            console_interval=console_interval,
        )
    finally:
        env.close()

    layout = build_output_layout(config)
    save_trajectory(layout["trajectories"] / "policy_demo_episode.npz", trajectory)
    print(
        f"policy_return={metrics['episode_return']:.3f} "
        f"success={metrics['success']} "
        f"completion={metrics['completion_rate']:.2f} "
        f"collisions={metrics['collision_count']}"
    )
    return metrics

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
import torch.nn.functional as F

from ..agents import HeuristicAgent, MAPPOAgent
from ..environments import WaypointEnvironment
from ..utils.config import Config, diagnose_torch_device_resolution, resolve_torch_device, save_config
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


def _lerp(start: float, end: float, alpha: float) -> float:
    """Linearly interpolate between two scalar values."""
    return float((1.0 - alpha) * start + alpha * end)


def _easy_workspace_bounds(hard_bounds: np.ndarray) -> np.ndarray:
    """Build an easier workspace with the same center but a tighter sampling volume."""
    easy_bounds = np.asarray(hard_bounds, dtype=np.float32).copy()
    for axis in (0, 1):
        center = float(np.mean(hard_bounds[axis]))
        half_span = float(hard_bounds[axis, 1] - hard_bounds[axis, 0]) * 0.3
        easy_bounds[axis, 0] = center - half_span
        easy_bounds[axis, 1] = center + half_span

    easy_bounds[2, 0] = hard_bounds[2, 0]
    z_span = float(hard_bounds[2, 1] - hard_bounds[2, 0])
    easy_bounds[2, 1] = min(hard_bounds[2, 1], hard_bounds[2, 0] + max(1.0, z_span * 0.7))
    if easy_bounds[2, 1] <= easy_bounds[2, 0] + 0.2:
        easy_bounds[2, 1] = min(hard_bounds[2, 1], easy_bounds[2, 0] + 0.2)
    return easy_bounds


def _scheduled_curriculum_alpha(total_episodes: int, episode_idx: int) -> float:
    """Monotonic difficulty target used as the anchor for curriculum sampling."""
    curriculum_horizon = max(1, int(round(total_episodes * 0.9)))
    if curriculum_horizon <= 1:
        return 1.0
    return min(1.0, episode_idx / float(curriculum_horizon - 1))


def _curriculum_alpha_for_episode(total_episodes: int, episode_idx: int) -> Tuple[float, float]:
    """Sample a difficulty that stays learnable without drifting into trivial resets."""
    scheduled_alpha = _scheduled_curriculum_alpha(total_episodes=total_episodes, episode_idx=episode_idx)
    if episode_idx < max(10, total_episodes // 12):
        actual_alpha = max(0.35, scheduled_alpha)
    elif episode_idx % 10 == 0:
        actual_alpha = max(0.5, scheduled_alpha * 0.85)
    else:
        actual_alpha = max(0.35, scheduled_alpha)
    return float(actual_alpha), float(scheduled_alpha)


def set_environment_difficulty(
    env: WaypointEnvironment,
    config: Config,
    alpha: float,
) -> Dict[str, float]:
    """Apply a fixed curriculum difficulty to the live environment."""
    hard_bounds = np.asarray(config.environment.workspace_bounds, dtype=np.float32)
    easy_bounds = _easy_workspace_bounds(hard_bounds)
    easy_waypoint_radius = max(config.environment.waypoint_radius * 1.6, config.environment.waypoint_radius + 0.3)
    easy_max_steps = max(int(round(config.environment.max_episode_steps * 1.2)), config.environment.max_episode_steps)

    env.workspace_bounds = ((1.0 - alpha) * easy_bounds + alpha * hard_bounds).astype(np.float32)
    env.waypoint_radius = _lerp(
        easy_waypoint_radius,
        config.environment.waypoint_radius,
        alpha,
    )
    env.max_episode_steps = int(
        round(_lerp(easy_max_steps, config.environment.max_episode_steps, alpha))
    )
    env.initial_spacing = _lerp(
        max(0.45, config.environment.initial_spacing * 0.8),
        config.environment.initial_spacing,
        alpha,
    )

    return {
        "curriculum_alpha": float(alpha),
        "curriculum_waypoint_radius": float(env.waypoint_radius),
        "curriculum_max_episode_steps": float(env.max_episode_steps),
    }


def apply_training_curriculum(
    env: WaypointEnvironment,
    config: Config,
    episode_idx: int,
    total_episodes: int,
) -> Dict[str, float]:
    """Ease the waypoint task early in training while rehearsing easier settings throughout."""
    if not config.training.curriculum:
        return {
            "curriculum_alpha": 1.0,
            "curriculum_target_alpha": 1.0,
            "curriculum_waypoint_radius": float(env.waypoint_radius),
            "curriculum_max_episode_steps": float(env.max_episode_steps),
        }

    alpha, target_alpha = _curriculum_alpha_for_episode(total_episodes=total_episodes, episode_idx=episode_idx)
    state = set_environment_difficulty(env=env, config=config, alpha=alpha)
    state["curriculum_target_alpha"] = float(target_alpha)
    return state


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
        reward_weights=dict(env_cfg.reward_weights),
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

    requested_device = config.agent.device
    resolved_device = resolve_torch_device(requested_device)
    diagnostic_message = diagnose_torch_device_resolution(requested_device)
    if requested_device != resolved_device:
        print(f"[INFO] Requested agent device '{requested_device}' resolved to '{resolved_device}'")
        config.agent.device = resolved_device
        if diagnostic_message:
            print(f"[INFO] {diagnostic_message}")
    elif requested_device == "auto":
        print(f"[INFO] Using torch device '{resolved_device}'")
        config.agent.device = resolved_device
        if diagnostic_message:
            print(f"[INFO] {diagnostic_message}")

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
        action_guidance_train=config.agent.action_guidance_train,
        action_guidance_eval=config.agent.action_guidance_eval,
        action_guidance_train_strength=config.agent.action_guidance_train_strength,
        action_guidance_eval_strength=config.agent.action_guidance_eval_strength,
        device=config.agent.device,
    )


def collect_heuristic_demonstrations(
    config: Config,
    env: WaypointEnvironment,
    num_episodes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Collect heuristic state-action pairs across a range of task difficulties."""
    heuristic_agent = create_agent(config, env, override_type="heuristic")
    observations: List[np.ndarray] = []
    actions: List[np.ndarray] = []
    difficulty_cycle = [1.0]
    if config.training.curriculum:
        difficulty_cycle = [1.0, 0.85, 0.7, 1.0, 0.55]

    try:
        for episode_idx in range(num_episodes):
            alpha = difficulty_cycle[episode_idx % len(difficulty_cycle)]
            if config.training.curriculum:
                set_environment_difficulty(env=env, config=config, alpha=alpha)
            obs, _ = env.reset(seed=config.environment.seed + 50_000 + episode_idx)
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action = heuristic_agent.select_action(obs)
                observations.append(np.asarray(obs, dtype=np.float32).copy())
                actions.append(np.asarray(action, dtype=np.float32).copy())
                obs, _, terminated, truncated, _ = env.step(action)
    finally:
        env._remove_debug_markers()

    return np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.float32)


def warmstart_agent_from_heuristic(
    agent,
    env: WaypointEnvironment,
    config: Config,
) -> Dict[str, float]:
    """Imitate the heuristic controller before PPO fine-tuning."""
    if not config.training.heuristic_warmstart or not isinstance(agent, MAPPOAgent):
        return {}

    observations, target_actions = collect_heuristic_demonstrations(
        config=config,
        env=env,
        num_episodes=config.training.heuristic_warmstart_episodes,
    )
    if observations.size == 0 or target_actions.size == 0:
        return {}

    observation_tensor = torch.as_tensor(observations, dtype=torch.float32, device=agent.device)
    action_tensor = torch.as_tensor(target_actions, dtype=torch.float32, device=agent.device)
    dataset_size = observation_tensor.shape[0]
    batch_size = min(256, dataset_size)
    total_loss = 0.0
    num_updates = 0

    agent.actor.train()
    for _ in range(config.training.heuristic_warmstart_epochs):
        permutation = torch.randperm(dataset_size, device=agent.device)
        for start in range(0, dataset_size, batch_size):
            batch_indices = permutation[start : start + batch_size]
            batch_obs = observation_tensor[batch_indices]
            batch_actions = action_tensor[batch_indices]

            target_pre_tanh = torch.atanh(batch_actions.clamp(-0.995, 0.995))
            predicted_means, _ = agent.actor(batch_obs)
            predicted_actions = torch.tanh(predicted_means)
            loss = F.mse_loss(predicted_means, target_pre_tanh) + 0.1 * F.mse_loss(predicted_actions, batch_actions)

            agent.actor_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), agent.max_grad_norm)
            agent.actor_optimizer.step()

            total_loss += float(loss.item())
            num_updates += 1

    avg_loss = total_loss / max(1, num_updates)
    return {
        "warmstart_loss": float(avg_loss),
        "warmstart_samples": float(dataset_size),
        "warmstart_updates": float(num_updates),
    }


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
        "reward_best_progress": float(np.sum(trajectory_data["reward_best_progress"])),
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


def write_training_progress_artifacts(
    train_records: List[Dict[str, float]],
    output_dir: str | Path,
    plot_dir: str | Path,
    window: int,
) -> pd.DataFrame:
    """Persist the current training metrics CSV and refresh plots during training."""
    train_df = pd.DataFrame(train_records)
    if not train_df.empty:
        train_df["moving_average_return"] = (
            train_df["episode_return"]
            .rolling(window=window, min_periods=1)
            .mean()
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "metrics.csv", index=False)
    plot_training_curves(
        metrics_df=train_df,
        output_dir=plot_dir,
        window=window,
    )
    return train_df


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

    warmstart_metrics = warmstart_agent_from_heuristic(agent=agent, env=env, config=config)
    if warmstart_metrics:
        print(
            f"warmstart_samples={int(warmstart_metrics['warmstart_samples'])} "
            f"warmstart_updates={int(warmstart_metrics['warmstart_updates'])} "
            f"warmstart_loss={warmstart_metrics['warmstart_loss']:.6f}"
        )

    train_records: List[Dict[str, float]] = []
    best_train_score = (-1.0, -1.0, -float("inf"))
    best_eval_score = (-1.0, -1.0, -float("inf"))
    best_eval_metadata: Optional[Dict[str, float | int]] = None
    best_model_path = layout["checkpoints"] / "best_model.pth"
    latest_model_path = layout["checkpoints"] / "latest.pth"
    best_model_metadata_path = layout["checkpoints"] / "best_model_metadata.json"
    train_example_saved = False

    total_episodes = config.training.num_episodes if num_episodes is None else int(num_episodes)
    start_time = time.time()

    try:
        for episode_idx in range(total_episodes):
            curriculum_state = apply_training_curriculum(env, config, episode_idx, total_episodes)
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
                "reward_waypoint": metrics["reward_waypoint"],
                "reward_progress": metrics["reward_progress"],
                "reward_best_progress": metrics["reward_best_progress"],
                "reward_collision": metrics["reward_collision"],
                "reward_effort": metrics["reward_effort"],
                "reward_time": metrics["reward_time"],
                "actor_loss": update_metrics.get("actor_loss", 0.0),
                "critic_loss": update_metrics.get("critic_loss", 0.0),
                "entropy": update_metrics.get("entropy", 0.0),
                "approx_kl": update_metrics.get("approx_kl", 0.0),
                "num_updates": update_metrics.get("num_updates", 0.0),
                "wall_clock_time": elapsed,
                **curriculum_state,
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
                record["eval_avg_episode_return"] = eval_summary.get("avg_episode_return", 0.0)
                score = (
                    eval_summary.get("success_rate", 0.0),
                    eval_summary.get("avg_completion_rate", 0.0),
                    eval_summary.get("avg_episode_return", 0.0),
                )
                if score > best_eval_score:
                    best_eval_score = score
                    best_eval_metadata = {
                        "episode": int(episode_idx + 1),
                        "success_rate": float(score[0]),
                        "avg_completion_rate": float(score[1]),
                        "avg_episode_return": float(score[2]),
                    }
                    agent.save(str(best_model_path))
                    save_json(best_model_metadata_path, best_eval_metadata)
                print(
                    f"eval episode={episode_idx + 1:04d} "
                    f"success_rate={record['eval_success_rate']:.3f} "
                    f"completion={record['eval_completion_rate']:.3f} "
                    f"avg_return={record['eval_avg_episode_return']:.3f}"
                )

            print(
                f"episode={episode_idx + 1:04d} "
                f"return={record['episode_return']:8.3f} "
                f"success={record['success']} "
                f"completion={record['completion_rate']:.2f} "
                f"visits={record['num_waypoint_visits']:2d} "
                f"collisions={record['collision_count']:3d} "
                f"updates={int(record['num_updates']):2d} "
                f"actor_loss={record['actor_loss']:+.4f} "
                f"critic_loss={record['critic_loss']:+.4f}"
            )

            if (
                (episode_idx + 1) % config.training.save_interval == 0
                or (episode_idx + 1) % config.training.eval_interval == 0
                or episode_idx + 1 == total_episodes
            ):
                write_training_progress_artifacts(
                    train_records=train_records,
                    output_dir=layout["train"],
                    plot_dir=layout["plots"],
                    window=config.training.moving_average_window,
                )
    finally:
        env.close()

    train_df = write_training_progress_artifacts(
        train_records=train_records,
        output_dir=layout["train"],
        plot_dir=layout["plots"],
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
        if train_records:
            last_record = train_records[-1]
            best_eval_metadata = {
                "episode": int(last_record["episode"]),
                "success_rate": float(last_record.get("eval_success_rate", 0.0)),
                "avg_completion_rate": float(last_record.get("eval_completion_rate", 0.0)),
                "avg_episode_return": float(last_record.get("eval_avg_episode_return", 0.0)),
            }
            save_json(best_model_metadata_path, best_eval_metadata)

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
    if best_eval_metadata is not None:
        summary["best_checkpoint"] = best_eval_metadata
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

"""Waypoint navigation environment for cooperative multi-agent UAV control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import gymnasium as gym
import numpy as np
import pybullet as p
from gymnasium import spaces
from gym_pybullet_drones.envs.MultiHoverAviary import MultiHoverAviary
from gym_pybullet_drones.utils.enums import ActionType, ObservationType

from .base_env import BaseEnvironment


def _as_action_type(value: ActionType | str) -> ActionType:
    """Normalize action type configuration values."""
    if isinstance(value, ActionType):
        return value
    normalized = str(value).strip().lower()
    for candidate in ActionType:
        if candidate.value == normalized or candidate.name.lower() == normalized:
            return candidate
    raise ValueError(f"Unsupported action type: {value}")


def _as_observation_type(value: ObservationType | str) -> ObservationType:
    """Normalize observation type configuration values."""
    if isinstance(value, ObservationType):
        return value
    normalized = str(value).strip().lower()
    for candidate in ObservationType:
        if candidate.value == normalized or candidate.name.lower() == normalized:
            return candidate
    raise ValueError(f"Unsupported observation type: {value}")


@dataclass
class RewardWeights:
    """Reward coefficients for waypoint navigation."""

    waypoint: float = 25.0
    progress: float = 8.0
    best_progress: float = 4.0
    collision: float = -15.0
    collision_ongoing_scale: float = 0.05
    effort: float = -0.005
    time: float = -0.003


class WaypointEnvironment(BaseEnvironment):
    """Cooperative waypoint environment with PyBullet drone dynamics."""

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(
        self,
        num_agents: int = 3,
        num_waypoints: int = 5,
        waypoint_radius: float = 0.5,
        collision_distance: float = 0.3,
        max_episode_steps: int = 300,
        obs: ObservationType | str = ObservationType.KIN,
        act: ActionType | str = ActionType.VEL,
        gui: bool = False,
        pyb_freq: int = 240,
        ctrl_freq: int = 30,
        workspace_bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
            (-2.0, 2.0),
            (-2.0, 2.0),
            (0.5, 2.0),
        ),
        seed: Optional[int] = 0,
        reward_weights: Optional[Dict[str, float]] = None,
        initial_spacing: float = 0.6,
        show_waypoint_markers: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(num_agents=num_agents, max_episode_steps=max_episode_steps, **kwargs)

        self.num_waypoints = int(num_waypoints)
        self.waypoint_radius = float(waypoint_radius)
        self.collision_distance = float(collision_distance)
        self.obs_type = _as_observation_type(obs)
        self.act_type = _as_action_type(act)
        self.gui = bool(gui)
        self.pyb_freq = int(pyb_freq)
        self.ctrl_freq = int(ctrl_freq)
        self.workspace_bounds = np.asarray(workspace_bounds, dtype=np.float32)
        self.initial_spacing = float(initial_spacing)
        self.show_waypoint_markers = bool(show_waypoint_markers)
        self.reward_weights = RewardWeights(**(reward_weights or {}))
        self.team_reward_mode = "sum"
        self.seed_value: Optional[int] = None
        self.rng = np.random.default_rng()

        if self.num_waypoints <= 0:
            raise ValueError("num_waypoints must be positive")
        if self.workspace_bounds.shape != (3, 2):
            raise ValueError("workspace_bounds must have shape (3, 2)")

        self._set_seed(seed)
        self._init_episode_state_containers()
        self._init_pybullet_env()
        self._setup_spaces()
        self._reset_task_state(generate_positions=True, generate_waypoints=True)

    @property
    def action_dim(self) -> int:
        """Per-agent action dimensionality."""
        if self.act_type in (ActionType.RPM, ActionType.VEL):
            return 4
        if self.act_type == ActionType.PID:
            return 3
        if self.act_type in (ActionType.ONE_D_RPM, ActionType.ONE_D_PID):
            return 1
        raise ValueError(f"Unsupported action type: {self.act_type}")

    def _set_seed(self, seed: Optional[int]) -> None:
        """Set the environment RNG state."""
        if seed is not None:
            self.seed_value = int(seed)
            self.rng = np.random.default_rng(self.seed_value)

    def _init_episode_state_containers(self) -> None:
        """Allocate episode-level trackers."""
        self.initial_positions = np.zeros((self.num_agents, 3), dtype=np.float32)
        self.waypoints = np.zeros((self.num_waypoints, 3), dtype=np.float32)
        self.current_waypoint_idx = np.zeros(self.num_agents, dtype=np.int64)
        self.waypoints_visited = np.zeros((self.num_agents, self.num_waypoints), dtype=bool)
        self.agent_completed = np.zeros(self.num_agents, dtype=bool)
        self.prev_distances = np.zeros(self.num_agents, dtype=np.float32)
        self.best_distances_to_target = np.zeros(self.num_agents, dtype=np.float32)
        self.best_distance_waypoint_idx = np.zeros(self.num_agents, dtype=np.int64)
        self.cumulative_collisions = 0
        self.active_collision_pairs: Set[Tuple[int, int]] = set()
        self.episode_team_reward = 0.0
        self.episode_reward_components_total = {
            "waypoint": 0.0,
            "progress": 0.0,
            "best_progress": 0.0,
            "collision": 0.0,
            "effort": 0.0,
            "time": 0.0,
        }
        self._debug_item_ids: List[int] = []

        self.position_history: List[np.ndarray] = []
        self.action_history: List[np.ndarray] = []
        self.team_reward_history: List[float] = []
        self.agent_reward_history: List[np.ndarray] = []
        self.current_waypoint_history: List[np.ndarray] = []
        self.completion_history: List[float] = []
        self.reward_component_history: List[Dict[str, np.ndarray]] = []
        self.waypoint_visit_events: List[Dict[str, float]] = []
        self.collision_events: List[Dict[str, float]] = []

    def _init_pybullet_env(self) -> None:
        """Create the wrapped PyBullet environment."""
        self.initial_positions = self._sample_initial_positions()
        self.pybullet_env = MultiHoverAviary(
            num_drones=self.num_agents,
            initial_xyzs=self.initial_positions,
            obs=self.obs_type,
            act=self.act_type,
            gui=self.gui,
            record=False,
            pyb_freq=self.pyb_freq,
            ctrl_freq=self.ctrl_freq,
        )

    def _setup_spaces(self) -> None:
        """Create Gym spaces for the enhanced observation."""
        self.base_obs_dim = 12
        self.local_obs_dim = 21 + self.num_waypoints

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.num_agents, self.local_obs_dim),
            dtype=np.float32,
        )
        self.action_space = self.pybullet_env.action_space

    def _reset_task_state(self, generate_positions: bool, generate_waypoints: bool) -> None:
        """Reset mission progress and trajectory logs."""
        if generate_positions:
            self.initial_positions = self._sample_initial_positions()
        if generate_waypoints:
            self.waypoints = self._sample_waypoints()

        self.current_waypoint_idx = np.zeros(self.num_agents, dtype=np.int64)
        self.waypoints_visited = np.zeros((self.num_agents, self.num_waypoints), dtype=bool)
        self.agent_completed = np.zeros(self.num_agents, dtype=bool)
        self.prev_distances = np.zeros(self.num_agents, dtype=np.float32)
        self.best_distances_to_target = np.zeros(self.num_agents, dtype=np.float32)
        self.best_distance_waypoint_idx = np.zeros(self.num_agents, dtype=np.int64)
        self.cumulative_collisions = 0
        self.active_collision_pairs = set()
        self.episode_team_reward = 0.0
        self.episode_reward_components_total = {
            "waypoint": 0.0,
            "progress": 0.0,
            "best_progress": 0.0,
            "collision": 0.0,
            "effort": 0.0,
            "time": 0.0,
        }

        self.position_history = []
        self.action_history = []
        self.team_reward_history = []
        self.agent_reward_history = []
        self.current_waypoint_history = []
        self.completion_history = []
        self.reward_component_history = []
        self.waypoint_visit_events = []
        self.collision_events = []

    def _sample_initial_positions(self) -> np.ndarray:
        """Place drones in a collision-free formation within the workspace."""
        x_bounds, y_bounds, z_bounds = self.workspace_bounds
        center = np.array(
            [
                (x_bounds[0] + x_bounds[1]) / 2.0,
                (y_bounds[0] + y_bounds[1]) / 2.0,
                min(max(z_bounds[0] + 0.15, 0.8), z_bounds[1] - 0.1),
            ],
            dtype=np.float32,
        )

        if self.num_agents == 1:
            return center.reshape(1, 3)

        span_xy = min(x_bounds[1] - x_bounds[0], y_bounds[1] - y_bounds[0])
        radius = min(max(self.initial_spacing, 0.45), max(0.45, 0.25 * span_xy))
        phase = float(self.rng.uniform(-np.pi, np.pi))
        angles = np.linspace(0.0, 2.0 * np.pi, self.num_agents, endpoint=False) + phase

        positions = np.stack(
            [
                center[0] + radius * np.cos(angles),
                center[1] + radius * np.sin(angles),
                np.full(self.num_agents, center[2], dtype=np.float32),
            ],
            axis=1,
        )
        positions[:, 0] = np.clip(positions[:, 0], x_bounds[0] + 0.2, x_bounds[1] - 0.2)
        positions[:, 1] = np.clip(positions[:, 1], y_bounds[0] + 0.2, y_bounds[1] - 0.2)
        positions[:, 2] = np.clip(positions[:, 2], z_bounds[0] + 0.1, z_bounds[1] - 0.1)
        return positions.astype(np.float32)

    def _sample_waypoints(self) -> np.ndarray:
        """Sample waypoint coordinates with separation constraints."""
        x_bounds, y_bounds, z_bounds = self.workspace_bounds
        waypoints: List[np.ndarray] = []

        target_min_separation = max(self.waypoint_radius * 1.5, 0.35)
        target_minimum_start_distance = max(self.waypoint_radius + 0.45, 0.75)
        relaxation_schedule = (1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1)

        def _sample_candidate() -> np.ndarray:
            return np.array(
                [
                    self.rng.uniform(x_bounds[0] + 0.2, x_bounds[1] - 0.2),
                    self.rng.uniform(y_bounds[0] + 0.2, y_bounds[1] - 0.2),
                    self.rng.uniform(max(z_bounds[0] + 0.2, 0.75), z_bounds[1] - 0.1),
                ],
                dtype=np.float32,
            )

        for _ in range(self.num_waypoints):
            candidate = None
            for relaxation in relaxation_schedule:
                min_separation = relaxation * target_min_separation
                minimum_start_distance = relaxation * target_minimum_start_distance
                for _attempt in range(250):
                    proposed = _sample_candidate()
                    if any(np.linalg.norm(proposed - existing) < min_separation for existing in waypoints):
                        continue
                    if np.min(np.linalg.norm(self.initial_positions - proposed, axis=1)) < minimum_start_distance:
                        continue
                    candidate = proposed
                    break
                if candidate is not None:
                    break

            if candidate is None:
                # If the exact constraints are infeasible, keep the waypoint that
                # maximizes clearance instead of silently dropping all spacing rules.
                best_candidate = None
                best_score = -np.inf
                for _attempt in range(250):
                    proposed = _sample_candidate()
                    start_clearance = float(np.min(np.linalg.norm(self.initial_positions - proposed, axis=1)))
                    waypoint_clearance = min(
                        (float(np.linalg.norm(proposed - existing)) for existing in waypoints),
                        default=float("inf"),
                    )
                    score = start_clearance + waypoint_clearance
                    if score > best_score:
                        best_score = score
                        best_candidate = proposed
                candidate = best_candidate if best_candidate is not None else _sample_candidate()
            waypoints.append(candidate)

        return np.asarray(waypoints, dtype=np.float32)

    def _sync_initial_positions_to_backend(self) -> None:
        """Push initial positions into the wrapped PyBullet environment."""
        self.pybullet_env.INIT_XYZS = self.initial_positions.copy()

    def _get_base_kinematics(self) -> np.ndarray:
        """Return the 12D kinematic state used in the local observation."""
        base_obs = self.pybullet_env._computeObs()
        if base_obs.shape[1] < self.base_obs_dim:
            raise RuntimeError(
                f"Expected at least {self.base_obs_dim} base observation dims, got {base_obs.shape[1]}"
            )
        return np.asarray(base_obs[:, : self.base_obs_dim], dtype=np.float32)

    def _compute_distance_to_targets(self, positions: np.ndarray) -> np.ndarray:
        """Distance from each agent to its current target waypoint."""
        distances = np.zeros(self.num_agents, dtype=np.float32)
        for agent_id in range(self.num_agents):
            if self.agent_completed[agent_id]:
                distances[agent_id] = 0.0
                continue
            target_idx = int(self.current_waypoint_idx[agent_id])
            distances[agent_id] = np.linalg.norm(positions[agent_id] - self.waypoints[target_idx])
        return distances

    def _get_obs(self) -> Tuple[np.ndarray, Dict]:
        """Build decentralized local observations for each agent."""
        kinematics = self._get_base_kinematics()
        positions = kinematics[:, 0:3]

        obs_list: List[np.ndarray] = []
        nearest_distances = []
        for agent_id in range(self.num_agents):
            pos = positions[agent_id]
            rpy = kinematics[agent_id, 3:6]
            vel = kinematics[agent_id, 6:9]
            ang_vel = kinematics[agent_id, 9:12]

            if self.agent_completed[agent_id]:
                target = pos
                relative_target = np.zeros(3, dtype=np.float32)
                distance_to_target = 0.0
            else:
                target_idx = int(self.current_waypoint_idx[agent_id])
                target = self.waypoints[target_idx]
                relative_target = target - pos
                distance_to_target = float(np.linalg.norm(relative_target))

            nearest_relative = np.zeros(3, dtype=np.float32)
            nearest_distance = 0.0
            if self.num_agents > 1:
                deltas = positions - pos
                distances = np.linalg.norm(deltas, axis=1)
                distances[agent_id] = np.inf
                nearest_idx = int(np.argmin(distances))
                nearest_distance = float(distances[nearest_idx])
                nearest_relative = deltas[nearest_idx].astype(np.float32)

            waypoint_index_norm = (
                float(self.current_waypoint_idx[agent_id]) / float(max(1, self.num_waypoints - 1))
                if not self.agent_completed[agent_id]
                else 1.0
            )

            agent_obs = np.concatenate(
                [
                    pos,
                    vel,
                    rpy,
                    ang_vel,
                    relative_target,
                    np.array([distance_to_target], dtype=np.float32),
                    np.array([waypoint_index_norm], dtype=np.float32),
                    self.waypoints_visited[agent_id].astype(np.float32),
                    nearest_relative,
                    np.array([nearest_distance], dtype=np.float32),
                ]
            )
            if agent_obs.shape[0] != self.local_obs_dim:
                raise RuntimeError(
                    f"Observation shape mismatch, expected {self.local_obs_dim} got {agent_obs.shape[0]}"
                )
            obs_list.append(agent_obs.astype(np.float32))
            nearest_distances.append(nearest_distance)

        observations = np.asarray(obs_list, dtype=np.float32)
        info = {
            "nearest_neighbor_distances": nearest_distances,
            "waypoints": self.waypoints.copy(),
        }
        return observations, info

    def _compute_collision_pairs(self, positions: np.ndarray) -> Tuple[List[Tuple[int, int, float]], float]:
        """Return unique collision pairs and the minimum inter-agent distance."""
        collision_pairs: List[Tuple[int, int, float]] = []
        min_distance = np.inf
        for agent_i in range(self.num_agents):
            for agent_j in range(agent_i + 1, self.num_agents):
                distance = float(np.linalg.norm(positions[agent_i] - positions[agent_j]))
                min_distance = min(min_distance, distance)
                if distance < self.collision_distance:
                    collision_pairs.append((agent_i, agent_j, distance))

        if self.num_agents < 2:
            min_distance = 0.0
        elif not np.isfinite(min_distance):
            min_distance = 0.0
        return collision_pairs, min_distance

    def _update_waypoint_progress(self, positions: np.ndarray) -> np.ndarray:
        """Advance agent waypoint indices and return completion bonuses."""
        waypoint_bonus = np.zeros(self.num_agents, dtype=np.float32)

        for agent_id in range(self.num_agents):
            if self.agent_completed[agent_id]:
                continue

            target_idx = int(self.current_waypoint_idx[agent_id])
            distance = float(np.linalg.norm(positions[agent_id] - self.waypoints[target_idx]))
            if distance > self.waypoint_radius:
                continue

            if self.waypoints_visited[agent_id, target_idx]:
                continue

            self.waypoints_visited[agent_id, target_idx] = True
            waypoint_bonus[agent_id] += self.reward_weights.waypoint
            self.waypoint_visit_events.append(
                {
                    "step": float(self.current_step),
                    "agent_id": float(agent_id),
                    "waypoint_index": float(target_idx),
                    "x": float(self.waypoints[target_idx, 0]),
                    "y": float(self.waypoints[target_idx, 1]),
                    "z": float(self.waypoints[target_idx, 2]),
                }
            )

            if target_idx == self.num_waypoints - 1:
                self.agent_completed[agent_id] = True
            else:
                self.current_waypoint_idx[agent_id] += 1

        return waypoint_bonus

    def _compute_best_progress_reward(self, distances_to_target: np.ndarray) -> np.ndarray:
        """Reward reaching a new best distance to the current waypoint."""
        best_progress_reward = np.zeros(self.num_agents, dtype=np.float32)

        for agent_id in range(self.num_agents):
            if self.agent_completed[agent_id]:
                continue

            target_idx = int(self.current_waypoint_idx[agent_id])
            if self.best_distance_waypoint_idx[agent_id] != target_idx:
                self.best_distance_waypoint_idx[agent_id] = target_idx
                self.best_distances_to_target[agent_id] = float(distances_to_target[agent_id])
                continue

            improvement = float(self.best_distances_to_target[agent_id] - distances_to_target[agent_id])
            if improvement <= 1e-6:
                continue

            best_progress_reward[agent_id] = self.reward_weights.best_progress * min(improvement, 0.5)
            self.best_distances_to_target[agent_id] = float(distances_to_target[agent_id])

        return best_progress_reward

    def _sync_best_distance_trackers(self, distances_to_target: np.ndarray) -> None:
        """Align best-distance trackers with the currently active waypoint for each agent."""
        for agent_id in range(self.num_agents):
            target_idx = int(self.current_waypoint_idx[agent_id])
            if self.agent_completed[agent_id]:
                self.best_distance_waypoint_idx[agent_id] = target_idx
                self.best_distances_to_target[agent_id] = 0.0
                continue

            if self.best_distance_waypoint_idx[agent_id] != target_idx:
                self.best_distance_waypoint_idx[agent_id] = target_idx
                self.best_distances_to_target[agent_id] = float(distances_to_target[agent_id])
                continue

            self.best_distances_to_target[agent_id] = min(
                float(self.best_distances_to_target[agent_id]),
                float(distances_to_target[agent_id]),
            )

    def _compute_reward(
        self,
        actions: np.ndarray,
        distances_to_target: np.ndarray,
        collision_pairs: List[Tuple[int, int, float]],
        waypoint_bonus: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Compute agent-level reward terms and the cooperative team reward."""
        distance_delta = np.clip(self.prev_distances - distances_to_target, -1.0, 1.0)
        progress_reward = self.reward_weights.progress * distance_delta
        best_progress_reward = self._compute_best_progress_reward(distances_to_target)
        effort_penalty = self.reward_weights.effort * np.linalg.norm(actions, axis=1)
        time_penalty = np.full(self.num_agents, self.reward_weights.time, dtype=np.float32)
        collision_penalty = np.zeros(self.num_agents, dtype=np.float32)
        current_collision_pairs: Set[Tuple[int, int]] = set()

        for agent_i, agent_j, distance in collision_pairs:
            pair_key = (int(agent_i), int(agent_j))
            current_collision_pairs.add(pair_key)
            collision_scale = (
                1.0 if pair_key not in self.active_collision_pairs else self.reward_weights.collision_ongoing_scale
            )
            collision_value = self.reward_weights.collision * collision_scale
            collision_penalty[agent_i] += collision_value
            collision_penalty[agent_j] += collision_value
            self.collision_events.append(
                {
                    "step": float(self.current_step),
                    "agent_i": float(agent_i),
                    "agent_j": float(agent_j),
                    "distance": float(distance),
                }
            )

        self.active_collision_pairs = current_collision_pairs
        reward_components = {
            "waypoint": waypoint_bonus.astype(np.float32),
            "progress": progress_reward.astype(np.float32),
            "best_progress": best_progress_reward.astype(np.float32),
            "collision": collision_penalty.astype(np.float32),
            "effort": effort_penalty.astype(np.float32),
            "time": time_penalty.astype(np.float32),
        }
        agent_rewards = sum(reward_components.values()).astype(np.float32)
        return agent_rewards, reward_components

    def _completion_rate(self) -> float:
        """Fraction of required waypoint visits completed in the current episode."""
        total_required = self.num_agents * self.num_waypoints
        return float(np.sum(self.waypoints_visited) / max(1, total_required))

    def _invalid_state(self, positions: np.ndarray) -> bool:
        """Detect unrecoverable simulator states."""
        if not np.isfinite(positions).all():
            return True
        bounds = self.workspace_bounds
        margin = 5.0
        if np.any(positions[:, 0] < bounds[0, 0] - margin) or np.any(positions[:, 0] > bounds[0, 1] + margin):
            return True
        if np.any(positions[:, 1] < bounds[1, 0] - margin) or np.any(positions[:, 1] > bounds[1, 1] + margin):
            return True
        if np.any(positions[:, 2] < 0.05) or np.any(positions[:, 2] > bounds[2, 1] + margin):
            return True
        return False

    def _record_step_history(
        self,
        positions: np.ndarray,
        actions: np.ndarray,
        team_reward: float,
        agent_rewards: np.ndarray,
        reward_components: Dict[str, np.ndarray],
    ) -> None:
        """Append step-level trajectory and reward data."""
        self.position_history.append(positions.astype(np.float32).copy())
        self.action_history.append(actions.astype(np.float32).copy())
        self.team_reward_history.append(float(team_reward))
        self.agent_reward_history.append(agent_rewards.astype(np.float32).copy())
        self.current_waypoint_history.append(self.current_waypoint_idx.astype(np.int64).copy())
        self.completion_history.append(self._completion_rate())
        self.reward_component_history.append(
            {name: values.astype(np.float32).copy() for name, values in reward_components.items()}
        )

    def _remove_debug_markers(self) -> None:
        """Remove existing PyBullet debug markers."""
        for item_id in self._debug_item_ids:
            try:
                p.removeUserDebugItem(item_id, physicsClientId=self.pybullet_env.CLIENT)
            except Exception:
                pass
        self._debug_item_ids.clear()

    def _draw_waypoint_markers(self) -> None:
        """Visualize waypoints in the PyBullet GUI."""
        if not self.gui or not self.show_waypoint_markers:
            return

        self._remove_debug_markers()
        size = max(self.waypoint_radius, 0.15)
        for idx, waypoint in enumerate(self.waypoints):
            color = [1.0, 0.15, 0.15]
            horizontal_line = p.addUserDebugLine(
                [waypoint[0] - size, waypoint[1], waypoint[2]],
                [waypoint[0] + size, waypoint[1], waypoint[2]],
                color,
                lineWidth=2.0,
                lifeTime=0,
                physicsClientId=self.pybullet_env.CLIENT,
            )
            vertical_line = p.addUserDebugLine(
                [waypoint[0], waypoint[1] - size, waypoint[2]],
                [waypoint[0], waypoint[1] + size, waypoint[2]],
                color,
                lineWidth=2.0,
                lifeTime=0,
                physicsClientId=self.pybullet_env.CLIENT,
            )
            label = p.addUserDebugText(
                f"WP {idx}",
                [waypoint[0], waypoint[1], waypoint[2] + 0.08],
                textColorRGB=[1.0, 1.0, 1.0],
                textSize=1.2,
                lifeTime=0,
                physicsClientId=self.pybullet_env.CLIENT,
            )
            self._debug_item_ids.extend([horizontal_line, vertical_line, label])

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment and return the initial enhanced observation."""
        super()._reset_episode()
        self._set_seed(seed)

        options = options or {}
        self._reset_task_state(
            generate_positions=options.get("initial_positions") is None,
            generate_waypoints=options.get("waypoints") is None,
        )
        if options.get("initial_positions") is not None:
            self.initial_positions = np.asarray(options["initial_positions"], dtype=np.float32)
        if options.get("waypoints") is not None:
            self.waypoints = np.asarray(options["waypoints"], dtype=np.float32)

        self._sync_initial_positions_to_backend()
        _, backend_info = self.pybullet_env.reset(seed=seed)
        self._draw_waypoint_markers()

        kinematics = self._get_base_kinematics()
        positions = kinematics[:, 0:3]
        self.prev_distances = self._compute_distance_to_targets(positions)
        self.best_distances_to_target = self.prev_distances.copy()
        self.best_distance_waypoint_idx = self.current_waypoint_idx.copy()
        self.position_history.append(positions.astype(np.float32).copy())
        self.current_waypoint_history.append(self.current_waypoint_idx.astype(np.int64).copy())
        self.completion_history.append(self._completion_rate())

        observations, obs_info = self._get_obs()
        info = {
            **backend_info,
            **obs_info,
            **self.get_info(),
            "team_reward": 0.0,
            "agent_rewards": np.zeros(self.num_agents, dtype=np.float32).tolist(),
            "reward_components": [
                {
                    "waypoint": 0.0,
                    "progress": 0.0,
                    "best_progress": 0.0,
                    "collision": 0.0,
                    "effort": 0.0,
                    "time": 0.0,
                }
                for _ in range(self.num_agents)
            ],
            "waypoints_visited": self.waypoints_visited.astype(int).tolist(),
            "current_waypoints": self.current_waypoint_idx.tolist(),
            "num_collisions_this_step": 0,
            "cumulative_collisions": 0,
            "completion_rate": self._completion_rate(),
            "success": False,
            "waypoints": self.waypoints.copy(),
            "initial_positions": self.initial_positions.copy(),
            "action_type": self.act_type.value,
            "observation_type": self.obs_type.value,
        }
        return observations, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one cooperative control step."""
        action_array = np.asarray(action, dtype=np.float32)
        expected_shape = (self.num_agents, self.action_dim)
        if action_array.shape != expected_shape:
            raise ValueError(f"Invalid action shape {action_array.shape}, expected {expected_shape}")
        if not np.isfinite(action_array).all():
            raise ValueError("Action contains NaN or Inf")

        clipped_action = np.clip(action_array, self.action_space.low, self.action_space.high).astype(np.float32)
        _, _, _, _, backend_info = self.pybullet_env.step(clipped_action)
        self._increment_step()

        kinematics = self._get_base_kinematics()
        positions = kinematics[:, 0:3]
        collision_pairs, min_inter_agent_distance = self._compute_collision_pairs(positions)
        distances_to_target = self._compute_distance_to_targets(positions)
        waypoint_bonus = self._update_waypoint_progress(positions)
        agent_rewards, reward_components = self._compute_reward(
            clipped_action,
            distances_to_target,
            collision_pairs,
            waypoint_bonus,
        )
        team_reward = float(np.sum(agent_rewards))
        self.episode_team_reward += team_reward
        self.cumulative_collisions += len(collision_pairs)

        for name, values in reward_components.items():
            self.episode_reward_components_total[name] += float(np.sum(values))

        success = bool(np.all(self.agent_completed))
        invalid_state = self._invalid_state(positions)
        terminated = success or invalid_state
        truncated = self.current_step >= self.max_episode_steps and not terminated

        observations, obs_info = self._get_obs()
        self.prev_distances = self._compute_distance_to_targets(positions)
        self._sync_best_distance_trackers(self.prev_distances)
        self._record_step_history(positions, clipped_action, team_reward, agent_rewards, reward_components)

        reward_components_per_agent = []
        for agent_id in range(self.num_agents):
            reward_components_per_agent.append(
                {name: float(values[agent_id]) for name, values in reward_components.items()}
            )

        info = {
            **backend_info,
            **obs_info,
            **self.get_info(),
            "team_reward": team_reward,
            "agent_rewards": agent_rewards.astype(np.float32).tolist(),
            "reward_components": reward_components_per_agent,
            "waypoints_visited": self.waypoints_visited.astype(int).tolist(),
            "current_waypoints": self.current_waypoint_idx.tolist(),
            "num_collisions_this_step": len(collision_pairs),
            "cumulative_collisions": self.cumulative_collisions,
            "collision_pairs": [[i, j] for i, j, _ in collision_pairs],
            "completion_rate": self._completion_rate(),
            "success": success and not truncated and not invalid_state,
            "invalid_state": invalid_state,
            "waypoints": self.waypoints.copy(),
            "min_inter_agent_distance": float(min_inter_agent_distance),
            "episode_team_reward": float(self.episode_team_reward),
        }
        return observations, team_reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        """Render the wrapped PyBullet environment."""
        return self.pybullet_env.render()

    def close(self) -> None:
        """Release simulator resources."""
        self._remove_debug_markers()
        if hasattr(self, "pybullet_env"):
            self.pybullet_env.close()

    def get_episode_data(self) -> Dict[str, np.ndarray]:
        """Return trajectory, event, and reward data for the current episode."""
        positions = np.asarray(self.position_history, dtype=np.float32)
        actions = np.asarray(self.action_history, dtype=np.float32)
        team_rewards = np.asarray(self.team_reward_history, dtype=np.float32)
        agent_rewards = np.asarray(self.agent_reward_history, dtype=np.float32)
        current_waypoints = np.asarray(self.current_waypoint_history, dtype=np.int64)
        completion = np.asarray(self.completion_history, dtype=np.float32)
        reward_components = {
            name: np.asarray([entry[name] for entry in self.reward_component_history], dtype=np.float32)
            if self.reward_component_history
            else np.zeros((0, self.num_agents), dtype=np.float32)
            for name in ("waypoint", "progress", "best_progress", "collision", "effort", "time")
        }

        done_flags = np.zeros(len(self.team_reward_history), dtype=np.bool_)
        truncated_flags = np.zeros(len(self.team_reward_history), dtype=np.bool_)
        if len(done_flags) > 0:
            final_success = bool(np.all(self.agent_completed))
            done_flags[-1] = final_success
            truncated_flags[-1] = not final_success and self.current_step >= self.max_episode_steps

        return {
            "positions": positions,
            "actions": actions,
            "team_rewards": team_rewards,
            "agent_rewards": agent_rewards,
            "waypoints": self.waypoints.astype(np.float32).copy(),
            "initial_positions": self.initial_positions.astype(np.float32).copy(),
            "current_waypoints": current_waypoints,
            "completion_rate": completion,
            "reward_waypoint": reward_components["waypoint"],
            "reward_progress": reward_components["progress"],
            "reward_best_progress": reward_components["best_progress"],
            "reward_collision": reward_components["collision"],
            "reward_effort": reward_components["effort"],
            "reward_time": reward_components["time"],
            "done": done_flags,
            "truncated": truncated_flags,
            "waypoint_visit_events": np.asarray(self.waypoint_visit_events, dtype=object),
            "collision_events": np.asarray(self.collision_events, dtype=object),
            "waypoints_visited": self.waypoints_visited.astype(np.int8).copy(),
        }

    def get_metrics(self) -> Dict[str, float]:
        """Return episode-level environment metrics."""
        base_metrics = super().get_metrics()
        path_lengths = np.zeros(self.num_agents, dtype=np.float32)
        positions = np.asarray(self.position_history, dtype=np.float32)
        if len(positions) > 1:
            deltas = np.diff(positions, axis=0)
            path_lengths = np.sum(np.linalg.norm(deltas, axis=2), axis=0)

        metrics = {
            **base_metrics,
            "team_return": float(self.episode_team_reward),
            "completion_rate": self._completion_rate(),
            "waypoints_visited": float(np.sum(self.waypoints_visited)),
            "cumulative_collisions": float(self.cumulative_collisions),
            "avg_path_length": float(np.mean(path_lengths)) if len(path_lengths) > 0 else 0.0,
            "success": float(np.all(self.agent_completed)),
        }
        metrics.update(
            {
                f"reward_component_{name}": float(value)
                for name, value in self.episode_reward_components_total.items()
            }
        )
        return metrics

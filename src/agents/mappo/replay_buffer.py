"""On-policy rollout buffer for MAPPO."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch


@dataclass
class RolloutTransition:
    """Single MAPPO transition with scalar team value targets."""

    obs: np.ndarray
    actions: np.ndarray
    reward: float
    next_obs: np.ndarray
    terminated: bool
    truncated: bool
    joint_log_prob: float
    per_agent_log_prob: np.ndarray
    value: float
    next_value: float


class ReplayBuffer:
    """Stores full on-policy episodes for PPO updates."""

    def __init__(
        self,
        capacity: int = 10000,
        num_agents: int = 3,
        obs_dim: int = 20,
        action_dim: int = 4,
        device: str = "cpu",
    ) -> None:
        self.capacity = int(capacity)
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.device = device

        self.episodes: List[List[RolloutTransition]] = []
        self.current_episode: List[RolloutTransition] = []
        self.transition_count = 0

    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
        truncated: bool,
        joint_log_prob: float,
        per_agent_log_prob: np.ndarray,
        value: float,
        next_value: float,
    ) -> None:
        """Append a transition to the active rollout."""
        transition = RolloutTransition(
            obs=np.asarray(obs, dtype=np.float32).copy(),
            actions=np.asarray(actions, dtype=np.float32).copy(),
            reward=float(reward),
            next_obs=np.asarray(next_obs, dtype=np.float32).copy(),
            terminated=bool(terminated),
            truncated=bool(truncated),
            joint_log_prob=float(joint_log_prob),
            per_agent_log_prob=np.asarray(per_agent_log_prob, dtype=np.float32).copy(),
            value=float(value),
            next_value=float(next_value),
        )
        self.current_episode.append(transition)
        self.transition_count += 1

        if terminated or truncated:
            self.episodes.append(self.current_episode.copy())
            self.current_episode.clear()
            self._trim_capacity()

    def _trim_capacity(self) -> None:
        """Drop the oldest complete episodes if capacity is exceeded."""
        while self.transition_count > self.capacity and self.episodes:
            removed = self.episodes.pop(0)
            self.transition_count -= len(removed)

    def compute_gae(
        self,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> Dict[str, np.ndarray]:
        """Compute scalar team advantages and returns for all buffered episodes."""
        observations: List[np.ndarray] = []
        actions: List[np.ndarray] = []
        joint_log_probs: List[float] = []
        per_agent_log_probs: List[np.ndarray] = []
        values: List[float] = []
        returns: List[float] = []
        advantages: List[float] = []

        for episode in self.episodes:
            if not episode:
                continue

            episode_advantages = np.zeros(len(episode), dtype=np.float32)
            gae = 0.0
            for index in reversed(range(len(episode))):
                transition = episode[index]
                bootstrap_mask = 0.0 if transition.terminated else 1.0
                delta = transition.reward + gamma * transition.next_value * bootstrap_mask - transition.value
                gae = delta + gamma * gae_lambda * bootstrap_mask * gae
                episode_advantages[index] = gae

            for transition, advantage in zip(episode, episode_advantages):
                observations.append(transition.obs)
                actions.append(transition.actions)
                joint_log_probs.append(transition.joint_log_prob)
                per_agent_log_probs.append(transition.per_agent_log_prob)
                values.append(transition.value)
                advantages.append(float(advantage))
                returns.append(float(advantage + transition.value))

        return {
            "observations": np.asarray(observations, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
            "joint_log_probs": np.asarray(joint_log_probs, dtype=np.float32),
            "per_agent_log_probs": np.asarray(per_agent_log_probs, dtype=np.float32),
            "values": np.asarray(values, dtype=np.float32),
            "advantages": np.asarray(advantages, dtype=np.float32),
            "returns": np.asarray(returns, dtype=np.float32),
        }

    def get_training_data(self, gamma: float = 0.99, gae_lambda: float = 0.95) -> Dict[str, torch.Tensor]:
        """Return all rollout data as tensors."""
        if not self.episodes:
            return {}

        arrays = self.compute_gae(gamma=gamma, gae_lambda=gae_lambda)
        if arrays["observations"].size == 0:
            return {}

        return {
            key: torch.as_tensor(value, dtype=torch.float32, device=self.device)
            for key, value in arrays.items()
        }

    def clear(self) -> None:
        """Remove all completed rollouts."""
        self.episodes.clear()
        self.current_episode.clear()
        self.transition_count = 0

    @property
    def num_episodes(self) -> int:
        """Number of completed episodes currently buffered."""
        return len(self.episodes)

    def is_ready(self, min_episodes: int = 1) -> bool:
        """Check whether enough on-policy data is available for an update."""
        return self.num_episodes >= min_episodes

    def __len__(self) -> int:
        """Total number of stored transitions."""
        return self.transition_count

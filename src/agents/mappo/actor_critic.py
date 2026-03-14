"""Actor-critic networks for continuous-control MAPPO."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.distributions import Normal


LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


def _build_mlp(input_dim: int, hidden_dim: int, num_layers: int) -> nn.Sequential:
    """Construct a simple feed-forward backbone."""
    layers = []
    current_dim = input_dim
    for _ in range(num_layers):
        layers.append(nn.Linear(current_dim, hidden_dim))
        layers.append(nn.Tanh())
        current_dim = hidden_dim
    return nn.Sequential(*layers)


class ActorNetwork(nn.Module):
    """Shared decentralized actor for all agents."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_agents: int = 3,
        action_std_init: float = 0.4,
        action_type: str = "continuous",
    ) -> None:
        super().__init__()

        if action_type != "continuous":
            raise ValueError("This MAPPO implementation supports continuous actions only")

        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.num_agents = int(num_agents)

        self.backbone = _build_mlp(self.obs_dim, hidden_dim, num_layers)
        self.mean_head = nn.Linear(hidden_dim, self.action_dim)
        initial_log_std = math.log(max(action_std_init, 1e-4))
        self.log_std = nn.Parameter(torch.full((1, 1, self.action_dim), initial_log_std))

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Orthogonal initialization for PPO-friendly networks."""
        if isinstance(module, nn.Linear):
            gain = 1.0 if module.out_features == 1 else 0.01
            nn.init.orthogonal_(module.weight, gain=gain)
            nn.init.constant_(module.bias, 0.0)

    def _validate_obs(self, obs: torch.Tensor) -> Tuple[int, int, int]:
        """Validate observation tensor shape."""
        if obs.ndim != 3:
            raise ValueError(f"Expected obs shape [batch, num_agents, obs_dim], got {tuple(obs.shape)}")
        batch_size, num_agents, obs_dim = obs.shape
        if num_agents != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} agents, got {num_agents}")
        if obs_dim != self.obs_dim:
            raise ValueError(f"Expected obs dim {self.obs_dim}, got {obs_dim}")
        return batch_size, num_agents, obs_dim

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return per-agent Gaussian mean and log-std parameters."""
        batch_size, num_agents, obs_dim = self._validate_obs(obs)
        flat_obs = obs.reshape(batch_size * num_agents, obs_dim)
        features = self.backbone(flat_obs)
        means = self.mean_head(features).reshape(batch_size, num_agents, self.action_dim)
        log_std = self.log_std.expand_as(means).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return means, log_std

    @staticmethod
    def _squashed_log_prob(
        base_dist: Normal, pre_tanh_actions: torch.Tensor, squashed_actions: torch.Tensor
    ) -> torch.Tensor:
        """Compute log-probabilities under a tanh-squashed Gaussian."""
        log_prob = base_dist.log_prob(pre_tanh_actions) - torch.log(
            1.0 - squashed_actions.pow(2) + 1e-6
        )
        return log_prob.sum(dim=-1)

    def get_action_and_logprob(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or deterministically produce bounded actions."""
        means, log_std = self.forward(obs)
        std = log_std.exp()
        base_dist = Normal(means, std)
        if deterministic:
            pre_tanh_actions = means
        else:
            pre_tanh_actions = base_dist.rsample()
        actions = torch.tanh(pre_tanh_actions)
        per_agent_log_prob = self._squashed_log_prob(base_dist, pre_tanh_actions, actions)
        joint_log_prob = per_agent_log_prob.sum(dim=1)
        entropy = (0.5 + 0.5 * math.log(2.0 * math.pi) + log_std).sum(dim=-1)
        return actions, joint_log_prob, per_agent_log_prob, entropy

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Evaluate stored actions under the current policy for PPO."""
        self._validate_obs(obs)
        if actions.ndim != 3:
            raise ValueError(
                f"Expected action shape [batch, num_agents, action_dim], got {tuple(actions.shape)}"
            )
        if actions.shape[1] != self.num_agents or actions.shape[2] != self.action_dim:
            raise ValueError(
                f"Expected action shape [batch, {self.num_agents}, {self.action_dim}], got {tuple(actions.shape)}"
            )

        means, log_std = self.forward(obs)
        std = log_std.exp()
        base_dist = Normal(means, std)
        clipped_actions = actions.clamp(-0.999999, 0.999999)
        pre_tanh_actions = torch.atanh(clipped_actions)
        per_agent_log_prob = self._squashed_log_prob(base_dist, pre_tanh_actions, clipped_actions)
        joint_log_prob = per_agent_log_prob.sum(dim=1)
        entropy = (0.5 + 0.5 * math.log(2.0 * math.pi) + log_std).sum(dim=-1)

        return {
            "joint_log_prob": joint_log_prob,
            "per_agent_log_prob": per_agent_log_prob,
            "entropy": entropy,
        }


class CriticNetwork(nn.Module):
    """Centralized scalar critic that consumes the joint observation."""

    def __init__(
        self,
        global_obs_dim: int,
        num_agents: int = 3,
        hidden_dim: int = 256,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.global_obs_dim = int(global_obs_dim)
        self.num_agents = int(num_agents)
        self.backbone = _build_mlp(self.global_obs_dim, hidden_dim, num_layers)
        self.value_head = nn.Linear(hidden_dim, 1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Orthogonal initialization for the centralized value function."""
        if isinstance(module, nn.Linear):
            gain = 1.0 if module.out_features == 1 else 0.01
            nn.init.orthogonal_(module.weight, gain=gain)
            nn.init.constant_(module.bias, 0.0)

    def forward(self, global_obs: torch.Tensor) -> torch.Tensor:
        """Predict a scalar team value per transition."""
        if global_obs.ndim == 3:
            global_obs = global_obs.reshape(global_obs.shape[0], -1)
        if global_obs.ndim != 2:
            raise ValueError(f"Expected critic input [batch, global_obs_dim], got {tuple(global_obs.shape)}")
        if global_obs.shape[1] != self.global_obs_dim:
            raise ValueError(f"Expected critic input dim {self.global_obs_dim}, got {global_obs.shape[1]}")
        features = self.backbone(global_obs)
        return self.value_head(features).squeeze(-1)

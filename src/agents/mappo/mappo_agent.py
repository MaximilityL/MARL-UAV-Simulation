"""MAPPO agent with a centralized critic and decentralized actors."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from ..base_agent import BaseAgent
from .actor_critic import ActorNetwork, CriticNetwork
from .replay_buffer import ReplayBuffer


class MAPPOAgent(BaseAgent):
    """Continuous-control MAPPO with scalar team value targets."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_agents: int = 3,
        hidden_dim: int = 256,
        num_layers: int = 3,
        lr_actor: float = 3e-4,
        lr_critic: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        buffer_capacity: int = 10000,
        ppo_epochs: int = 8,
        mini_batch_size: int = 128,
        rollout_episodes: int = 4,
        action_std_init: float = 0.4,
        action_type: str = "continuous",
        device: str = "cpu",
        **kwargs,
    ) -> None:
        super().__init__(obs_dim, action_dim, num_agents, device, **kwargs)

        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_epsilon = float(clip_epsilon)
        self.entropy_coef = float(entropy_coef)
        self.value_coef = float(value_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.ppo_epochs = int(ppo_epochs)
        self.mini_batch_size = int(mini_batch_size)
        self.rollout_episodes = int(rollout_episodes)
        self.action_type = action_type

        self.global_obs_dim = self.obs_dim * self.num_agents

        self.actor = ActorNetwork(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_agents=self.num_agents,
            action_std_init=action_std_init,
            action_type=action_type,
        ).to(self.device)
        self.critic = CriticNetwork(
            global_obs_dim=self.global_obs_dim,
            num_agents=self.num_agents,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        ).to(self.device)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.buffer = ReplayBuffer(
            capacity=buffer_capacity,
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            device=self.device,
        )

        self._pending_transition: Optional[Dict[str, np.ndarray | float]] = None

    def _observation_tensor(self, observation: np.ndarray) -> torch.Tensor:
        """Convert a single joint observation into a batch tensor."""
        obs = np.asarray(observation, dtype=np.float32)
        expected_shape = (self.num_agents, self.obs_dim)
        if obs.shape != expected_shape:
            raise ValueError(f"Expected observation shape {expected_shape}, got {obs.shape}")
        return torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

    def _critic_value(self, observation: np.ndarray) -> float:
        """Evaluate the centralized critic on a single transition."""
        with torch.no_grad():
            obs_tensor = self._observation_tensor(observation)
            value = self.critic(obs_tensor).item()
        return float(value)

    def select_action(self, observation: np.ndarray) -> np.ndarray:
        """Sample an action from the actor and cache PPO bookkeeping."""
        deterministic = not self.training_mode
        with torch.no_grad():
            obs_tensor = self._observation_tensor(observation)
            actions, joint_log_prob, per_agent_log_prob, _ = self.actor.get_action_and_logprob(
                obs_tensor,
                deterministic=deterministic,
            )
            value = self.critic(obs_tensor)

        action_np = actions.squeeze(0).cpu().numpy().astype(np.float32)
        self._pending_transition = {
            "obs": np.asarray(observation, dtype=np.float32).copy(),
            "actions": action_np.copy(),
            "joint_log_prob": float(joint_log_prob.squeeze(0).cpu().item()),
            "per_agent_log_prob": per_agent_log_prob.squeeze(0).cpu().numpy().astype(np.float32),
            "value": float(value.squeeze(0).cpu().item()),
        }
        self.increment_step()
        return action_np

    def store_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict] = None,
    ) -> None:
        """Store an on-policy transition for later PPO updates."""
        if not self.training_mode or self._pending_transition is None:
            return

        info = info or {}
        terminated = bool(info.get("terminated", done))
        truncated = bool(info.get("truncated", False))
        next_value = 0.0 if terminated else self._critic_value(next_obs)

        pending_obs = np.asarray(self._pending_transition["obs"], dtype=np.float32)
        pending_actions = np.asarray(self._pending_transition["actions"], dtype=np.float32)
        if pending_obs.shape != np.asarray(obs, dtype=np.float32).shape or not np.allclose(pending_obs, obs):
            raise ValueError("Stored observation does not match the most recent action selection")
        if pending_actions.shape != np.asarray(action, dtype=np.float32).shape:
            raise ValueError("Stored action shape does not match environment action shape")

        self.buffer.add(
            obs=pending_obs,
            actions=pending_actions,
            reward=float(reward),
            next_obs=np.asarray(next_obs, dtype=np.float32),
            terminated=terminated,
            truncated=truncated,
            joint_log_prob=float(self._pending_transition["joint_log_prob"]),
            per_agent_log_prob=np.asarray(self._pending_transition["per_agent_log_prob"], dtype=np.float32),
            value=float(self._pending_transition["value"]),
            next_value=float(next_value),
        )
        self._pending_transition = None

    def update(self, experiences: List[Tuple] | None = None) -> Dict[str, float]:
        """Run PPO updates when enough complete rollout episodes are available."""
        if not self.buffer.is_ready(min_episodes=self.rollout_episodes):
            return {
                "actor_loss": 0.0,
                "critic_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "num_updates": 0.0,
            }

        batch = self.buffer.get_training_data(gamma=self.gamma, gae_lambda=self.gae_lambda)
        if not batch:
            return {
                "actor_loss": 0.0,
                "critic_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "num_updates": 0.0,
            }

        observations = batch["observations"]
        actions = batch["actions"]
        old_joint_log_probs = batch["joint_log_probs"]
        advantages = batch["advantages"]
        returns = batch["returns"]

        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        dataset_size = observations.shape[0]
        indices = torch.arange(dataset_size, device=self.device)

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        total_approx_kl = 0.0
        num_updates = 0

        for _ in range(self.ppo_epochs):
            permutation = indices[torch.randperm(dataset_size, device=self.device)]
            for start in range(0, dataset_size, self.mini_batch_size):
                batch_indices = permutation[start : start + self.mini_batch_size]
                batch_obs = observations[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_joint_log_probs = old_joint_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                evaluation = self.actor.evaluate_actions(batch_obs, batch_actions)
                new_joint_log_probs = evaluation["joint_log_prob"]
                entropy = evaluation["entropy"].sum(dim=1).mean()
                ratio = torch.exp(new_joint_log_probs - batch_old_joint_log_probs)

                unclipped_objective = ratio * batch_advantages
                clipped_objective = torch.clamp(
                    ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon
                ) * batch_advantages
                actor_loss = -torch.min(unclipped_objective, clipped_objective).mean()

                predicted_values = self.critic(batch_obs)
                critic_loss = F.mse_loss(predicted_values, batch_returns)

                self.actor_optimizer.zero_grad()
                total_actor_objective = actor_loss - self.entropy_coef * entropy
                total_actor_objective.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                value_loss = self.value_coef * critic_loss
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

                approx_kl = (batch_old_joint_log_probs - new_joint_log_probs).mean().abs()
                total_actor_loss += float(actor_loss.item())
                total_critic_loss += float(critic_loss.item())
                total_entropy += float(entropy.item())
                total_approx_kl += float(approx_kl.item())
                num_updates += 1

        self.buffer.clear()
        if num_updates == 0:
            num_updates = 1

        avg_actor_loss = total_actor_loss / num_updates
        avg_critic_loss = total_critic_loss / num_updates
        avg_entropy = total_entropy / num_updates
        avg_approx_kl = total_approx_kl / num_updates
        self.log_loss(avg_actor_loss + avg_critic_loss)

        return {
            "actor_loss": avg_actor_loss,
            "critic_loss": avg_critic_loss,
            "entropy": avg_entropy,
            "approx_kl": avg_approx_kl,
            "num_updates": float(num_updates),
        }

    def save(self, path: str) -> None:
        """Serialize the actor, critic, and optimizer states."""
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
                "step_count": self.step_count,
                "episode_rewards": self.episode_rewards,
                "losses": self.losses,
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "num_agents": self.num_agents,
            },
            path,
        )

    def load(self, path: str) -> None:
        """Restore a serialized agent state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        if "actor_optimizer_state_dict" in checkpoint:
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        if "critic_optimizer_state_dict" in checkpoint:
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
        self.step_count = checkpoint.get("step_count", 0)
        self.episode_rewards = checkpoint.get("episode_rewards", [])
        self.losses = checkpoint.get("losses", [])

    def set_training_mode(self, training: bool) -> None:
        """Sync PyTorch module modes with the high-level agent flag."""
        super().set_training_mode(training)
        if training:
            self.actor.train()
            self.critic.train()
        else:
            self.actor.eval()
            self.critic.eval()

    def get_metrics(self) -> Dict[str, float]:
        """Report training state useful for logging."""
        base_metrics = super().get_metrics()
        return {
            **base_metrics,
            "buffer_transitions": float(len(self.buffer)),
            "buffer_episodes": float(self.buffer.num_episodes),
        }

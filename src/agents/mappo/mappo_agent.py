"""
MAPPO (Multi-Agent Proximal Policy Optimization) agent implementation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional

from ..base_agent import BaseAgent
from .actor_critic import ActorNetwork, CriticNetwork
from .replay_buffer import ReplayBuffer


class MAPPOAgent(BaseAgent):
    """
    Multi-Agent Proximal Policy Optimization agent.
    
    Implements centralized training with decentralized execution:
    - Centralized critic has access to all agents' information
    - Decentralized actors only use local observations
    - Uses GAE for advantage estimation
    - PPO-style clipped objective
    """
    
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
        ppo_epochs: int = 10,
        mini_batch_size: int = 64,
        action_type: str = "continuous",
        device: str = "cpu",
        **kwargs
    ):
        """
        Initialize MAPPO agent.
        
        Args:
            obs_dim: Dimension of local observations per agent
            action_dim: Dimension of actions per agent
            num_agents: Number of agents
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
            lr_actor: Learning rate for actor
            lr_critic: Learning rate for critic
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            clip_epsilon: PPO clipping parameter
            entropy_coef: Entropy regularization coefficient
            value_coef: Value function coefficient
            max_grad_norm: Maximum gradient norm for clipping
            buffer_capacity: Replay buffer capacity
            ppo_epochs: Number of PPO update epochs per training step
            mini_batch_size: Mini-batch size for PPO updates
            action_type: "continuous" or "discrete"
            device: Device for computation
        """
        super().__init__(obs_dim, action_dim, num_agents, device, **kwargs)
        
        # Hyperparameters
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        self.action_type = action_type
        
        # Global observation dimension for critic
        self.global_obs_dim = obs_dim * num_agents
        
        # Initialize networks
        self.actor = ActorNetwork(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_agents=num_agents,
            action_type=action_type
        ).to(device)
        
        self.critic = CriticNetwork(
            global_obs_dim=self.global_obs_dim,
            num_agents=num_agents,
            hidden_dim=hidden_dim,
            num_layers=num_layers
        ).to(device)
        
        # Initialize optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # Initialize replay buffer
        self.buffer = ReplayBuffer(
            capacity=buffer_capacity,
            num_agents=num_agents,
            obs_dim=obs_dim,
            action_dim=action_dim,
            device=device
        )
        
        # Training state
        self.current_obs = None
        self.current_actions = None
        self.current_log_probs = None
        self.current_values = None
    
    def select_action(self, observation: np.ndarray) -> np.ndarray:
        """Select action based on observation."""
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
            
            # Get actions and log probabilities
            actions, log_probs, _ = self.actor.get_action_and_logprob(
                obs_tensor, deterministic=not self.training_mode
            )
            
            # Get value estimates
            global_obs = obs_tensor.view(obs_tensor.shape[0], -1)
            values = self.critic(global_obs)
            
            # Store for training
            if self.training_mode:
                self.current_obs = observation
                self.current_actions = actions.cpu().numpy().squeeze(0)
                self.current_log_probs = log_probs.cpu().numpy().squeeze(0)
                self.current_values = values.cpu().numpy().squeeze(0)
            
            return actions.cpu().numpy().squeeze(0)
    
    def store_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict] = None
    ) -> None:
        """Store transition in replay buffer."""
        if not self.training_mode:
            return
        
        # Handle multi-agent rewards
        if isinstance(reward, (list, np.ndarray)):
            rewards = np.array(reward)
        else:
            rewards = np.full(self.num_agents, reward)
        
        # Add to buffer
        self.buffer.add(
            obs=self.current_obs,
            actions=self.current_actions,
            rewards=rewards,
            next_obs=next_obs,
            done=done,
            log_probs=self.current_log_probs,
            values=self.current_values
        )
    
    def update(self, experiences: List[Tuple] = None) -> Dict[str, float]:
        """Update agent using PPO algorithm."""
        if not self.buffer.is_ready():
            return {"loss": 0.0}
        
        # Get training data with GAE
        training_data = self.buffer.get_training_data()
        if not training_data:
            return {"loss": 0.0}
        
        observations = training_data['observations']
        actions = training_data['actions']
        old_log_probs = training_data['log_probs']
        old_values = training_data['values']
        advantages = training_data['advantages']
        returns = training_data['returns']
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy_loss = 0.0
        
        # PPO updates
        for epoch in range(self.ppo_epochs):
            # Create mini-batches
            indices = torch.randperm(observations.size(0))
            
            for start in range(0, observations.size(0), self.mini_batch_size):
                end = start + self.mini_batch_size
                batch_indices = indices[start:end]
                
                batch_obs = observations[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_old_values = old_values[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Actor update
                _, new_log_probs, entropy = self.actor.get_action_and_logprob(batch_obs)
                
                # Compute ratio
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # PPO clipped objective
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy.mean()
                
                # Update actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()
                
                # Critic update
                global_obs = batch_obs.view(batch_obs.size(0), -1)
                new_values = self.critic(global_obs)
                critic_loss = nn.MSELoss()(new_values, batch_returns)
                
                # Update critic
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()
                
                # Accumulate losses
                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy_loss += entropy.mean().item()
        
        # Clear episode data
        self.buffer.clear_episodes()
        
        # Log metrics
        num_updates = self.ppo_epochs * (observations.size(0) // self.mini_batch_size + 1)
        avg_actor_loss = total_actor_loss / num_updates
        avg_critic_loss = total_critic_loss / num_updates
        avg_entropy = total_entropy_loss / num_updates
        
        self.log_loss(avg_actor_loss + avg_critic_loss)
        
        return {
            "actor_loss": avg_actor_loss,
            "critic_loss": avg_critic_loss,
            "entropy": avg_entropy,
            "total_loss": avg_actor_loss + avg_critic_loss
        }
    
    def save(self, path: str) -> None:
        """Save agent state."""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'step_count': self.step_count,
            'episode_rewards': self.episode_rewards,
            'losses': self.losses
        }, path)
    
    def load(self, path: str) -> None:
        """Load agent state."""
        try:
            checkpoint = torch.load(path, map_location=self.device)
            
            self.actor.load_state_dict(checkpoint['actor_state_dict'])
            self.critic.load_state_dict(checkpoint['critic_state_dict'])
            self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
            self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
            
            self.step_count = checkpoint.get('step_count', 0)
            self.episode_rewards = checkpoint.get('episode_rewards', [])
            self.losses = checkpoint.get('losses', [])
            
        except Exception as e:
            print(f"Failed to load checkpoint: {e}")
    
    def get_metrics(self) -> Dict[str, float]:
        """Get agent metrics."""
        base_metrics = super().get_metrics()
        
        # Add MAPPO-specific metrics
        mappo_metrics = {
            "buffer_size": float(len(self.buffer)),
            "num_episodes": float(len(self.buffer.episode_data))
        }
        
        return {**base_metrics, **mappo_metrics}

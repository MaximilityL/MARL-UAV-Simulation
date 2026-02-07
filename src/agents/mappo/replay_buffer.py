"""
Replay buffer for MAPPO algorithm.
"""

import numpy as np
import torch
from typing import List, Dict, Tuple, Optional
from collections import deque


class ReplayBuffer:
    """Experience replay buffer for MAPPO training."""
    
    def __init__(
        self,
        capacity: int = 10000,
        num_agents: int = 3,
        obs_dim: int = 20,
        action_dim: int = 4,
        device: str = "cpu"
    ):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
            num_agents: Number of agents
            obs_dim: Dimension of observations
            action_dim: Dimension of actions
            device: Device for tensor operations
        """
        self.capacity = capacity
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        
        # Buffer storage
        self.observations = np.zeros((capacity, num_agents, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, num_agents, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, num_agents), dtype=np.float32)
        self.next_observations = np.zeros((capacity, num_agents, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.log_probs = np.zeros((capacity, num_agents), dtype=np.float32)
        self.values = np.zeros((capacity, num_agents), dtype=np.float32)
        
        # Tracking
        self.size = 0
        self.pointer = 0
        
        # Episode tracking for GAE
        self.episode_data = []
        self.current_episode = []
    
    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        done: bool,
        log_probs: np.ndarray,
        values: np.ndarray
    ) -> None:
        """Add a transition to the buffer."""
        # Store transition
        self.observations[self.pointer] = obs
        self.actions[self.pointer] = actions
        self.rewards[self.pointer] = rewards
        self.next_observations[self.pointer] = next_obs
        self.dones[self.pointer] = float(done)
        self.log_probs[self.pointer] = log_probs
        self.values[self.pointer] = values
        
        # Add to current episode
        self.current_episode.append({
            'obs': obs.copy(),
            'actions': actions.copy(),
            'rewards': rewards.copy(),
            'next_obs': next_obs.copy(),
            'done': done,
            'log_probs': log_probs.copy(),
            'values': values.copy()
        })
        
        # If episode ended, store it
        if done:
            self.episode_data.append(self.current_episode.copy())
            self.current_episode.clear()
        
        # Update pointer and size
        self.pointer = (self.pointer + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample a batch of transitions."""
        if self.size < batch_size:
            batch_size = self.size
        
        indices = np.random.choice(self.size, batch_size, replace=False)
        
        return {
            'observations': torch.FloatTensor(self.observations[indices]).to(self.device),
            'actions': torch.FloatTensor(self.actions[indices]).to(self.device),
            'rewards': torch.FloatTensor(self.rewards[indices]).to(self.device),
            'next_observations': torch.FloatTensor(self.next_observations[indices]).to(self.device),
            'dones': torch.FloatTensor(self.dones[indices]).to(self.device),
            'log_probs': torch.FloatTensor(self.log_probs[indices]).to(self.device),
            'values': torch.FloatTensor(self.values[indices]).to(self.device)
        }
    
    def get_episode_data(self) -> List[Dict]:
        """Get all completed episode data for GAE computation."""
        return self.episode_data
    
    def clear_episodes(self) -> None:
        """Clear episode data after computing advantages."""
        self.episode_data.clear()
    
    def compute_gae(
        self,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        next_value: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Generalized Advantage Estimation (GAE) for all episodes.
        
        Args:
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            next_value: Value estimate for next state
            
        Returns:
            advantages: Computed advantages
            returns: Computed returns
        """
        all_advantages = []
        all_returns = []
        
        for episode in self.episode_data:
            episode_length = len(episode)
            advantages = np.zeros((episode_length, self.num_agents))
            returns = np.zeros((episode_length, self.num_agents))
            
            # Initialize with next value if provided
            if next_value is not None:
                next_values = np.tile(next_value, (episode_length + 1, 1))
            else:
                next_values = np.zeros((episode_length + 1, self.num_agents))
            
            # Compute GAE backwards
            gae = np.zeros(self.num_agents)
            for t in reversed(range(episode_length)):
                rewards = episode[t]['rewards']
                values = episode[t]['values']
                done = episode[t]['done']
                
                # Bootstrap from next value if not done
                if t == episode_length - 1:
                    next_val = next_values[t] if not done else np.zeros(self.num_agents)
                else:
                    next_val = episode[t + 1]['values']
                
                # TD error
                delta = rewards + gamma * next_val * (1 - done) - values
                
                # GAE
                gae = delta + gamma * gae_lambda * (1 - done) * gae
                advantages[t] = gae
                
                # Returns
                returns[t] = advantages[t] + values
            
            all_advantages.extend(advantages)
            all_returns.extend(returns)
        
        return np.array(all_advantages), np.array(all_returns)
    
    def get_training_data(self) -> Dict[str, torch.Tensor]:
        """Get all training data with computed advantages."""
        if not self.episode_data:
            return {}
        
        # Compute GAE
        advantages, returns = self.compute_gae()
        
        # Flatten episode data
        all_obs = []
        all_actions = []
        all_log_probs = []
        all_values = []
        
        for episode in self.episode_data:
            for transition in episode:
                all_obs.append(transition['obs'])
                all_actions.append(transition['actions'])
                all_log_probs.append(transition['log_probs'])
                all_values.append(transition['values'])
        
        return {
            'observations': torch.FloatTensor(np.array(all_obs)).to(self.device),
            'actions': torch.FloatTensor(np.array(all_actions)).to(self.device),
            'log_probs': torch.FloatTensor(np.array(all_log_probs)).to(self.device),
            'values': torch.FloatTensor(np.array(all_values)).to(self.device),
            'advantages': torch.FloatTensor(advantages).to(self.device),
            'returns': torch.FloatTensor(returns).to(self.device)
        }
    
    def __len__(self) -> int:
        """Get current buffer size."""
        return self.size
    
    def is_ready(self, min_size: int = 1000) -> bool:
        """Check if buffer has enough data for training."""
        return self.size >= min_size or len(self.episode_data) > 0

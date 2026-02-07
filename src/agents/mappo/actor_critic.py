"""
Actor-Critic networks for MAPPO algorithm.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from torch.distributions import Categorical


class ActorNetwork(nn.Module):
    """Actor network for MAPPO - outputs policy distribution for each agent."""
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_agents: int = 3,
        action_type: str = "continuous"  # "continuous" or "discrete"
    ):
        """
        Initialize actor network.
        
        Args:
            obs_dim: Dimension of local observations
            action_dim: Dimension of action space
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
            num_agents: Number of agents
            action_type: Type of action space
        """
        super(ActorNetwork, self).__init__()
        
        self.num_agents = num_agents
        self.action_dim = action_dim
        self.action_type = action_type
        
        # Build network layers
        layers = []
        input_dim = obs_dim
        
        for i in range(num_layers):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(hidden_dim))
            input_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # Policy heads for each agent
        if action_type == "discrete":
            self.policy_heads = nn.ModuleList([
                nn.Linear(hidden_dim, action_dim) for _ in range(num_agents)
            ])
        else:  # continuous
            # Mean and log_std for continuous actions
            self.mean_heads = nn.ModuleList([
                nn.Linear(hidden_dim, action_dim) for _ in range(num_agents)
            ])
            self.log_std_heads = nn.ModuleList([
                nn.Linear(hidden_dim, action_dim) for _ in range(num_agents)
            ])
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize network weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.orthogonal_(module.weight, gain=0.01)
            torch.nn.init.constant_(module.bias, 0)
    
    def forward(self, obs):
        """
        Forward pass through actor network.
        
        Args:
            obs: Local observations [batch_size, num_agents, obs_dim]
            
        Returns:
            action_output: Action outputs for each agent
        """
        batch_size, num_agents, obs_dim = obs.shape
        
        # Extract features for all agents
        obs_flat = obs.view(-1, obs_dim)
        features = self.feature_extractor(obs_flat)
        features = features.view(batch_size, num_agents, -1)
        
        # Generate action outputs for each agent
        if self.action_type == "discrete":
            action_logits = []
            for i in range(num_agents):
                logits = self.policy_heads[i](features[:, i, :])
                action_logits.append(logits)
            action_output = torch.stack(action_logits, dim=1)
        else:  # continuous
            action_means = []
            action_log_stds = []
            for i in range(num_agents):
                mean = self.mean_heads[i](features[:, i, :])
                log_std = self.log_std_heads[i](features[:, i, :])
                action_means.append(mean)
                action_log_stds.append(log_std)
            action_output = (torch.stack(action_means, dim=1), torch.stack(action_log_stds, dim=1))
        
        return action_output
    
    def get_action_and_logprob(self, obs, deterministic=False):
        """
        Get actions and log probabilities.
        
        Args:
            obs: Local observations
            deterministic: Whether to take deterministic actions
            
        Returns:
            actions: Selected actions
            log_probs: Log probabilities of actions
            entropy: Policy entropy
        """
        action_output = self.forward(obs)
        
        if self.action_type == "discrete":
            action_logits = action_output
            action_probs = F.softmax(action_logits, dim=-1)
            
            if deterministic:
                actions = torch.argmax(action_probs, dim=-1)
                log_probs = F.log_softmax(action_logits, dim=-1)
                log_probs = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
                entropy = -(action_probs * F.log_softmax(action_logits, dim=-1)).sum(dim=-1)
            else:
                dist = Categorical(action_probs)
                actions = dist.sample()
                log_probs = dist.log_prob(actions)
                entropy = dist.entropy()
        else:  # continuous
            action_means, action_log_stds = action_output
            action_stds = torch.exp(action_log_stds)
            
            if deterministic:
                actions = action_means
                # For deterministic actions, compute log prob at the mean
                log_probs = -0.5 * torch.sum(action_log_stds + ((actions - action_means) ** 2) / (action_stds ** 2 + 1e-8), dim=-1)
                entropy = torch.zeros_like(log_probs)
            else:
                dist = torch.distributions.Normal(action_means, action_stds)
                actions = dist.sample()
                log_probs = dist.log_prob(actions).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1)
        
        return actions, log_probs, entropy


class CriticNetwork(nn.Module):
    """Centralized critic network for MAPPO - has access to all agents' information."""
    
    def __init__(
        self,
        global_obs_dim: int,
        num_agents: int = 3,
        hidden_dim: int = 256,
        num_layers: int = 3
    ):
        """
        Initialize critic network.
        
        Args:
            global_obs_dim: Dimension of global observations (all agents combined)
            num_agents: Number of agents
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
        """
        super(CriticNetwork, self).__init__()
        
        self.num_agents = num_agents
        
        # Build network layers
        layers = []
        input_dim = global_obs_dim
        
        for i in range(num_layers):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(hidden_dim))
            input_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # Value head outputs single value for the whole team
        self.value_head = nn.Linear(hidden_dim, 1)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize network weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.orthogonal_(module.weight, gain=1.0)
            torch.nn.init.constant_(module.bias, 0)
    
    def forward(self, global_obs):
        """
        Forward pass through critic network.
        
        Args:
            global_obs: Global observations [batch_size, global_obs_dim]
            
        Returns:
            values: State values [batch_size, 1]
        """
        features = self.feature_extractor(global_obs)
        values = self.value_head(features)
        return values

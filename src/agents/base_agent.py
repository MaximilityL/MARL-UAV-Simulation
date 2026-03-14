"""
Base agent class for all UAV control algorithms.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import torch


class BaseAgent(ABC):
    """Abstract base class for all agents."""
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_agents: int = 1,
        device: str = "cpu",
        **kwargs
    ):
        """
        Initialize base agent.
        
        Args:
            obs_dim: Dimension of observations
            action_dim: Dimension of actions
            num_agents: Number of agents
            device: Device for computation ('cpu' or 'cuda')
        """
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        self.device = device
        
        # Training state
        self.training_mode = True
        self.step_count = 0
        
        # Metrics
        self.episode_rewards: List[float] = []
        self.losses: List[float] = []
        
    @abstractmethod
    def select_action(self, observation: np.ndarray) -> np.ndarray:
        """Select action based on observation."""
        pass
    
    @abstractmethod
    def update(self, experiences: List[Tuple]) -> Dict[str, float]:
        """Update agent based on experiences."""
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """Save agent state to file."""
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """Load agent state from file."""
        pass
    
    def store_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict] = None
    ) -> None:
        """Store a transition for learning."""
        # Default implementation - can be overridden
        pass
    
    def set_training_mode(self, training: bool) -> None:
        """Set training mode."""
        self.training_mode = training
    
    def eval(self) -> None:
        """Set agent to evaluation mode."""
        self.set_training_mode(False)
    
    def train(self) -> None:
        """Set agent to training mode."""
        self.set_training_mode(True)
    
    def get_metrics(self) -> Dict[str, float]:
        """Get agent metrics."""
        return {
            "step_count": float(self.step_count),
            "avg_reward": np.mean(self.episode_rewards) if self.episode_rewards else 0.0,
            "avg_loss": np.mean(self.losses) if self.losses else 0.0
        }
    
    def reset_metrics(self) -> None:
        """Reset agent metrics."""
        self.episode_rewards.clear()
        self.losses.clear()
        self.step_count = 0
    
    def log_episode_reward(self, reward: float) -> None:
        """Log episode reward."""
        self.episode_rewards.append(reward)
    
    def log_loss(self, loss: float) -> None:
        """Log training loss."""
        self.losses.append(loss)
    
    def increment_step(self) -> None:
        """Increment step counter."""
        self.step_count += 1


class RandomAgent(BaseAgent):
    """Random agent for baseline testing."""
    
    def __init__(self, obs_dim: int, action_dim: int, **kwargs):
        super().__init__(obs_dim, action_dim, **kwargs)
        self.action_space_low = -1.0
        self.action_space_high = 1.0
    
    def select_action(self, observation: np.ndarray) -> np.ndarray:
        """Select random action."""
        if self.num_agents == 1:
            return np.random.uniform(
                self.action_space_low, 
                self.action_space_high, 
                (1, self.action_dim)
            )
        else:
            return np.random.uniform(
                self.action_space_low,
                self.action_space_high,
                (self.num_agents, self.action_dim)
            )
    
    def update(self, experiences: List[Tuple]) -> Dict[str, float]:
        """Random agent doesn't learn."""
        return {"loss": 0.0}
    
    def save(self, path: str) -> None:
        """Random agent has nothing to save."""
        pass
    
    def load(self, path: str) -> None:
        """Random agent has nothing to load."""
        pass


class HeuristicAgent(BaseAgent):
    """Simple heuristic agent for waypoint navigation."""
    
    def __init__(self, obs_dim: int, action_dim: int, **kwargs):
        super().__init__(obs_dim, action_dim, **kwargs)
        self.gain_p = 1.5
        self.gain_d = 0.4
        self.repulsion_gain = 0.8
        self.repulsion_distance = 0.75
    
    def select_action(self, observation: np.ndarray) -> np.ndarray:
        """Select action using simple PD controller."""
        if self.num_agents == 1:
            obs = np.asarray(observation, dtype=np.float32)
            if obs.ndim == 2:
                if obs.shape[0] != 1:
                    raise ValueError(f"Expected a single-agent observation, got shape {obs.shape}")
                obs = obs[0]
            return self._compute_action(obs)[None, :]
        else:
            actions = []
            for i in range(self.num_agents):
                action = self._compute_action(observation[i])
                actions.append(action)
            return np.array(actions)
    
    def _compute_action(self, obs: np.ndarray) -> np.ndarray:
        """Compute action for single agent using PD control."""
        obs = np.asarray(obs, dtype=np.float32)
        vel = obs[3:6]
        relative_target = obs[12:15]
        nearest_relative = obs[-4:-1]
        nearest_distance = float(obs[-1])

        desired_velocity = self.gain_p * relative_target - self.gain_d * vel
        if nearest_distance > 1e-6 and nearest_distance < self.repulsion_distance:
            repulsion = -self.repulsion_gain * nearest_relative / (nearest_distance ** 2 + 1e-6)
            desired_velocity = desired_velocity + repulsion

        if self.action_dim == 4:
            speed = np.linalg.norm(desired_velocity)
            if speed > 1e-6:
                direction = desired_velocity / speed
            else:
                direction = np.zeros(3, dtype=np.float32)
            action = np.concatenate([direction, [np.clip(speed, 0.0, 1.0)]])
        elif self.action_dim == 3:
            action = desired_velocity
        else:
            action = np.array([np.clip(desired_velocity[2], -1.0, 1.0)], dtype=np.float32)

        return np.clip(action, -1.0, 1.0).astype(np.float32)
    
    def update(self, experiences: List[Tuple]) -> Dict[str, float]:
        """Heuristic agent doesn't learn."""
        return {"loss": 0.0}
    
    def save(self, path: str) -> None:
        """Heuristic agent has minimal state to save."""
        state = {
            "gain_p": self.gain_p,
            "gain_d": self.gain_d
        }
        np.save(path, state)
    
    def load(self, path: str) -> None:
        """Load heuristic agent parameters."""
        try:
            state = np.load(path, allow_pickle=True).item()
            self.gain_p = state.get("gain_p", 1.0)
            self.gain_d = state.get("gain_d", 0.1)
        except:
            pass  # Use defaults if loading fails

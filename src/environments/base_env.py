"""
Base environment class for all UAV simulations.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any, Optional
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class BaseEnvironment(gym.Env, ABC):
    """Abstract base class for all UAV environments."""
    
    def __init__(
        self,
        num_agents: int = 3,
        max_episode_steps: int = 1000,
        render_mode: Optional[str] = None,
        **kwargs
    ):
        super().__init__()
        
        self.num_agents = num_agents
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode
        
        # Episode tracking
        self.current_step = 0
        self.episode_count = 0
        
        # Must be set by subclasses
        self.observation_space = None
        self.action_space = None
        
    @abstractmethod
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment and return initial observation."""
        pass
    
    @abstractmethod
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step in the environment."""
        pass
    
    @abstractmethod
    def render(self) -> Optional[np.ndarray]:
        """Render the environment."""
        pass
    
    @abstractmethod
    def close(self) -> None:
        """Clean up environment resources."""
        pass
    
    def get_agent_obs(self, agent_id: int) -> np.ndarray:
        """Get observation for specific agent."""
        obs, _ = self._get_obs()
        if obs.shape[0] > agent_id:
            return obs[agent_id]
        return obs[0]  # Fallback
    
    def get_agent_reward(self, agent_id: int, action: np.ndarray) -> float:
        """Get reward for specific agent."""
        return self._compute_reward(action)[agent_id] if hasattr(self, '_compute_reward') else 0.0
    
    def get_done(self) -> bool:
        """Check if episode is done."""
        return self.current_step >= self.max_episode_steps
    
    def get_info(self) -> Dict[str, Any]:
        """Get additional environment information."""
        return {
            "episode_step": self.current_step,
            "episode_count": self.episode_count,
            "num_agents": self.num_agents
        }
    
    def _validate_action(self, action: np.ndarray) -> bool:
        """Validate action shape and values."""
        if self.action_space is None:
            return False
        
        try:
            self.action_space.contains(action)
            return True
        except:
            return False
    
    def _increment_step(self) -> None:
        """Increment step counter."""
        self.current_step += 1
    
    def _reset_episode(self) -> None:
        """Reset episode-specific variables."""
        self.current_step = 0
        self.episode_count += 1
    
    def get_metrics(self) -> Dict[str, float]:
        """Get environment-specific metrics."""
        return {
            "episode_length": self.current_step,
            "episode_count": self.episode_count
        }

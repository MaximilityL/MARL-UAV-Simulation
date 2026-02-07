"""
Core simulation management for UAV framework.
"""

from typing import Dict, List, Any, Optional, Union
import time
import logging
from dataclasses import dataclass

from ..environments import BaseEnvironment
from ..agents import BaseAgent
from .registry import registry


@dataclass
class SimulationConfig:
    """Configuration for simulation runs."""
    environment: str
    agent: str
    num_episodes: int = 1000
    max_steps: int = 1000
    render: bool = False
    save_freq: int = 100
    log_freq: int = 10
    device: str = "cpu"


class Simulation:
    """Main simulation controller."""
    
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.env: Optional[BaseEnvironment] = None
        self.agent: Optional[BaseAgent] = None
        self.logger = logging.getLogger(__name__)
        
        # Metrics
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.success_rates: List[float] = []
        
    def setup(self) -> None:
        """Initialize environment and agent."""
        # Get environment class
        env_class = registry.get_environment(self.config.environment)
        if env_class is None:
            raise ValueError(f"Environment '{self.config.environment}' not found in registry")
        
        # Get agent class
        agent_class = registry.get_agent(self.config.agent)
        if agent_class is None:
            raise ValueError(f"Agent '{self.config.agent}' not found in registry")
        
        # Initialize environment
        self.env = env_class()
        
        # Initialize agent
        self.agent = agent_class(
            obs_dim=self.env.observation_space.shape[0],
            action_dim=self.env.action_space.shape[0],
            device=self.config.device
        )
        
        self.logger.info(f"Setup complete: {self.config.environment} + {self.config.agent}")
    
    def run_episode(self, episode_id: int) -> Dict[str, Any]:
        """Run a single episode."""
        if self.env is None or self.agent is None:
            raise RuntimeError("Simulation not setup. Call setup() first.")
        
        obs, info = self.env.reset()
        episode_reward = 0.0
        episode_length = 0
        done = False
        truncated = False
        
        while not (done or truncated) and episode_length < self.config.max_steps:
            # Get action from agent
            action = self.agent.select_action(obs)
            
            # Step environment
            next_obs, reward, done, truncated, info = self.env.step(action)
            
            # Store experience (for learning agents)
            self.agent.store_transition(obs, action, reward, next_obs, done)
            
            # Update metrics
            episode_reward += reward
            episode_length += 1
            
            obs = next_obs
            
            # Render if requested
            if self.config.render:
                self.env.render()
        
        # Episode summary
        episode_info = {
            "episode_id": episode_id,
            "reward": episode_reward,
            "length": episode_length,
            "success": info.get("success", False),
            "final_obs": obs,
            "info": info
        }
        
        return episode_info
    
    def run(self) -> Dict[str, Any]:
        """Run the complete simulation."""
        if self.env is None or self.agent is None:
            self.setup()
        
        self.logger.info(f"Starting simulation: {self.config.num_episodes} episodes")
        
        start_time = time.time()
        
        for episode in range(self.config.num_episodes):
            episode_info = self.run_episode(episode)
            
            # Store metrics
            self.episode_rewards.append(episode_info["reward"])
            self.episode_lengths.append(episode_info["length"])
            
            # Log progress
            if episode % self.config.log_freq == 0:
                avg_reward = sum(self.episode_rewards[-self.config.log_freq:]) / self.config.log_freq
                self.logger.info(f"Episode {episode}: Avg reward = {avg_reward:.2f}")
            
            # Save checkpoint
            if episode % self.config.save_freq == 0:
                self.save_checkpoint(episode)
        
        total_time = time.time() - start_time
        
        # Final summary
        results = {
            "total_episodes": self.config.num_episodes,
            "total_time": total_time,
            "avg_reward": sum(self.episode_rewards) / len(self.episode_rewards),
            "avg_length": sum(self.episode_lengths) / len(self.episode_lengths),
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "success_rate": sum(1 for r in self.episode_rewards if r > 0) / len(self.episode_rewards)
        }
        
        self.logger.info(f"Simulation complete: Avg reward = {results['avg_reward']:.2f}")
        
        return results
    
    def save_checkpoint(self, episode: int) -> None:
        """Save simulation checkpoint."""
        if self.agent is not None:
            checkpoint_path = f"checkpoints/episode_{episode}.pth"
            self.agent.save(checkpoint_path)
            self.logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load simulation checkpoint."""
        if self.agent is not None:
            self.agent.load(checkpoint_path)
            self.logger.info(f"Checkpoint loaded: {checkpoint_path}")
    
    def close(self) -> None:
        """Clean up simulation resources."""
        if self.env is not None:
            self.env.close()
        self.logger.info("Simulation closed")

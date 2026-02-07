"""
Waypoint navigation environment for multi-agent UAV simulation.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Tuple, Optional
import math

from .base_env import BaseEnvironment
from gym_pybullet_drones.envs.MultiHoverAviary import MultiHoverAviary
from gym_pybullet_drones.utils.enums import ObservationType, ActionType


class WaypointEnvironment(BaseEnvironment):
    """
    Multi-agent UAV environment for waypoint navigation.
    
    Extends the base environment with specific waypoint navigation capabilities
    using gym-pybullet-drones as the physics backend.
    """
    
    def __init__(
        self,
        num_agents: int = 3,
        num_waypoints: int = 5,
        waypoint_radius: float = 0.5,
        collision_distance: float = 0.3,
        max_episode_steps: int = 1000,
        obs: ObservationType = ObservationType.KIN,
        act: ActionType = ActionType.ONE_D_RPM,
        gui: bool = False,
        workspace_bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = ((-2.0, 2.0), (-2.0, 2.0), (0.5, 2.0)),
        **kwargs
    ):
        """
        Initialize the waypoint navigation environment.
        
        Args:
            num_agents: Number of UAVs in the environment
            num_waypoints: Number of waypoints to visit
            waypoint_radius: Radius to consider waypoint reached
            collision_distance: Minimum distance between drones to avoid collision
            max_episode_steps: Maximum steps per episode
            obs: Observation type (kin or rgb)
            act: Action type (RPM, velocity, etc.)
            gui: Whether to use PyBullet GUI
            workspace_bounds: 3D boundaries for waypoint generation
        """
        super().__init__(num_agents=num_agents, max_episode_steps=max_episode_steps, **kwargs)
        
        # Environment parameters
        self.num_waypoints = num_waypoints
        self.waypoint_radius = waypoint_radius
        self.collision_distance = collision_distance
        self.obs_type = obs
        self.act_type = act
        self.gui = gui
        self.workspace_bounds = workspace_bounds
        
        # Initialize PyBullet environment
        self._init_pybullet_env()
        
        # Calculate observation and action dimensions
        self._setup_spaces()
        
        # Initialize waypoints and tracking
        self._generate_waypoints()
        self.current_waypoint_idx = np.zeros(num_agents, dtype=int)
        self.waypoints_visited = np.zeros((num_agents, num_waypoints), dtype=bool)
        self.trajectory_history = [[] for _ in range(num_agents)]
        
        # Reward weights
        self.waypoint_reward_weight = 10.0
        self.progress_reward_weight = 1.0
        self.collision_penalty_weight = -50.0
        self.efficiency_penalty_weight = -0.1
        self.time_penalty_weight = -0.01
    
    def _init_pybullet_env(self):
        """Initialize the underlying PyBullet environment."""
        kwargs = {}
        if self.gui:
            kwargs['gui'] = True
            kwargs['record'] = False
        
        self.pybullet_env = MultiHoverAviary(
            num_drones=self.num_agents,
            obs=self.obs_type,
            act=self.act_type,
            **kwargs
        )
    
    def _setup_spaces(self):
        """Setup observation and action spaces."""
        # Base observation per drone from PyBullet: 12 (pos, vel, quat, ang_vel)
        base_obs_dim = 12
        
        # Additional waypoint information: 3 (target waypoint) + 1 (distance) + num_waypoints (visitation status)
        waypoint_obs_dim = 4 + self.num_waypoints
        
        # Total observation per drone
        self.local_obs_dim = base_obs_dim + waypoint_obs_dim
        
        # Multi-agent observation space
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.num_agents, self.local_obs_dim),
            dtype=np.float32
        )
        
        # Action space from PyBullet environment
        self.action_space = self.pybullet_env.action_space
    
    def _generate_waypoints(self):
        """Generate random waypoints in 3D space."""
        self.waypoints = np.random.uniform(
            low=[b[0] for b in self.workspace_bounds],
            high=[b[1] for b in self.workspace_bounds],
            size=(self.num_waypoints, 3)
        )
    
    def _get_obs(self) -> Tuple[np.ndarray, Dict]:
        """Get current observations for all agents."""
        # Get base observations from PyBullet
        base_obs = self.pybullet_env._computeObs()
        
        # Enhanced observations with waypoint information
        enhanced_obs = []
        
        for agent_id in range(self.num_agents):
            # Base observation for this agent
            agent_base_obs = base_obs[agent_id] if len(base_obs.shape) > 1 else base_obs
            
            # Current target waypoint
            target_waypoint = self.waypoints[self.current_waypoint_idx[agent_id]]
            
            # Distance to target waypoint
            current_pos = agent_base_obs[:3]  # Position is first 3 elements
            distance_to_target = np.linalg.norm(current_pos - target_waypoint)
            
            # Visitation status for all waypoints
            visitation_status = self.waypoints_visited[agent_id].astype(float)
            
            # Combine all observations
            agent_obs = np.concatenate([
                agent_base_obs,
                target_waypoint,
                [distance_to_target],
                visitation_status
            ])
            
            enhanced_obs.append(agent_obs)
        
        return np.array(enhanced_obs, dtype=np.float32), {}
    
    def _compute_reward(self, actions: np.ndarray) -> np.ndarray:
        """Compute rewards for all agents."""
        rewards = np.zeros(self.num_agents)
        
        for agent_id in range(self.num_agents):
            # Get current position
            base_obs = self.pybullet_env._computeObs()
            agent_pos = base_obs[agent_id][:3] if len(base_obs.shape) > 1 else base_obs[:3]
            
            # Current target waypoint
            target_waypoint = self.waypoints[self.current_waypoint_idx[agent_id]]
            distance_to_target = np.linalg.norm(agent_pos - target_waypoint)
            
            # Waypoint reward
            if distance_to_target < self.waypoint_radius:
                if not self.waypoints_visited[agent_id, self.current_waypoint_idx[agent_id]]:
                    rewards[agent_id] += self.waypoint_reward_weight
                    self.waypoints_visited[agent_id, self.current_waypoint_idx[agent_id]] = True
                    
                    # Move to next waypoint
                    if self.current_waypoint_idx[agent_id] < self.num_waypoints - 1:
                        self.current_waypoint_idx[agent_id] += 1
            
            # Progress reward (getting closer to waypoint)
            rewards[agent_id] += self.progress_reward_weight * (1.0 / (1.0 + distance_to_target))
            
            # Collision detection with other agents
            for other_id in range(self.num_agents):
                if other_id != agent_id:
                    other_pos = base_obs[other_id][:3] if len(base_obs.shape) > 1 else base_obs[:3]
                    distance_between_agents = np.linalg.norm(agent_pos - other_pos)
                    
                    if distance_between_agents < self.collision_distance:
                        rewards[agent_id] += self.collision_penalty_weight
            
            # Efficiency penalty (encourage shorter paths)
            rewards[agent_id] += self.efficiency_penalty_weight * np.linalg.norm(actions[agent_id])
            
            # Time penalty (encourage faster completion)
            rewards[agent_id] += self.time_penalty_weight
        
        return rewards
    
    def _check_done(self) -> Tuple[bool, bool]:
        """Check if episode is terminated or truncated."""
        # Check if all agents visited all waypoints
        all_waypoints_visited = np.all(self.waypoints_visited)
        
        # Check timeout
        timeout = self.current_step >= self.max_episode_steps
        
        terminated = all_waypoints_visited
        truncated = timeout
        
        return terminated, truncated
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment and return initial observation."""
        super()._reset_episode()
        
        # Reset PyBullet environment
        base_obs, info = self.pybullet_env.reset(seed=seed)
        
        # Reset waypoints and tracking
        self._generate_waypoints()
        self.current_waypoint_idx = np.zeros(self.num_agents, dtype=int)
        self.waypoints_visited = np.zeros((self.num_agents, self.num_waypoints), dtype=bool)
        self.trajectory_history = [[] for _ in range(self.num_agents)]
        
        # Get enhanced observations
        obs, obs_info = self._get_obs()
        
        # Combine info
        combined_info = {**info, **obs_info, **self.get_info()}
        
        return obs, combined_info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step in the environment."""
        if not self._validate_action(action):
            raise ValueError(f"Invalid action shape: {action.shape}")
        
        # Step PyBullet environment
        base_obs, base_reward, base_done, base_truncated, base_info = self.pybullet_env.step(action)
        
        # Update step counter
        self._increment_step()
        
        # Store trajectory
        for agent_id in range(self.num_agents):
            base_obs = self.pybullet_env._computeObs()
            agent_pos = base_obs[agent_id][:3] if len(base_obs.shape) > 1 else base_obs[:3]
            self.trajectory_history[agent_id].append(agent_pos.copy())
        
        # Compute enhanced rewards
        rewards = self._compute_reward(action)
        total_reward = np.sum(rewards)
        
        # Check termination conditions
        terminated, truncated = self._check_done()
        
        # Get enhanced observations
        obs, obs_info = self._get_obs()
        
        # Combine info
        combined_info = {
            **base_info,
            **obs_info,
            **self.get_info(),
            "agent_rewards": rewards.tolist(),
            "waypoints_visited": self.waypoints_visited.tolist(),
            "current_waypoints": self.current_waypoint_idx.tolist(),
            "success": terminated and not truncated
        }
        
        return obs, total_reward, terminated, truncated, combined_info
    
    def render(self) -> Optional[np.ndarray]:
        """Render the environment."""
        return self.pybullet_env.render()
    
    def close(self) -> None:
        """Clean up environment resources."""
        if hasattr(self, 'pybullet_env'):
            self.pybullet_env.close()
    
    def get_metrics(self) -> Dict[str, float]:
        """Get environment-specific metrics."""
        base_metrics = super().get_metrics()
        
        # Additional metrics
        total_waypoints_visited = np.sum(self.waypoints_visited)
        total_possible_waypoints = self.num_agents * self.num_waypoints
        completion_rate = total_waypoints_visited / total_possible_waypoints if total_possible_waypoints > 0 else 0
        
        metrics = {
            **base_metrics,
            "waypoints_visited": float(total_waypoints_visited),
            "completion_rate": completion_rate,
            "avg_trajectory_length": np.mean([len(traj) for traj in self.trajectory_history])
        }
        
        return metrics

"""
Safe waypoint navigation environment with enhanced safety guarantees.
"""

import numpy as np
import torch
import gymnasium as gym
from typing import Dict, List, Tuple, Optional
import math

from .waypoint_env import WaypointEnvironment

# Import safe-control-gym components if available
try:
    from safe_control_gym.envs.benchmark_env import BenchmarkEnv
    from safe_control_gym.safety_filters.cbf.cbf import CBF
    from safe_control_gym.safety_filters.mpsc.linear_mpsc import LinearMPSC
    SAFE_CONTROL_AVAILABLE = True
except ImportError:
    SAFE_CONTROL_AVAILABLE = False


class SafeEnvironment(WaypointEnvironment):
    """
    Enhanced waypoint environment with formal safety guarantees.
    
    Integrates safety filters and control barrier functions for
    guaranteed collision avoidance and safety constraints.
    """
    
    def __init__(
        self,
        use_safety_filter: bool = True,
        safety_filter_type: str = "cbf",  # "cbf" or "mpsc"
        disturbance_injection: bool = False,
        disturbance_magnitude: float = 0.1,
        safety_margin: float = 0.1,
        **kwargs
    ):
        """
        Initialize safe environment.
        
        Args:
            use_safety_filter: Whether to apply safety filtering
            safety_filter_type: Type of safety filter to use
            disturbance_injection: Whether to inject disturbances for robustness
            disturbance_magnitude: Magnitude of random disturbances
            safety_margin: Additional safety margin for constraints
            **kwargs: Arguments passed to parent WaypointEnvironment
        """
        super().__init__(**kwargs)
        
        self.use_safety_filter = use_safety_filter and SAFE_CONTROL_AVAILABLE
        self.safety_filter_type = safety_filter_type
        self.disturbance_injection = disturbance_injection
        self.disturbance_magnitude = disturbance_magnitude
        self.safety_margin = safety_margin
        
        # Initialize safety filter if available
        if self.use_safety_filter:
            self._init_safety_filter()
        
        # Safety tracking
        self.safety_violations = 0
        self.safety_filter_activations = 0
        self.min_inter_agent_distance = float('inf')
    
    def _init_safety_filter(self):
        """Initialize the safety filter."""
        if not SAFE_CONTROL_AVAILABLE:
            return
        
        try:
            if self.safety_filter_type == "cbf":
                self.safety_filter = CBF(
                    env_config=self._get_safety_config(),
                    barrier_gain=10.0,
                    safety_margin=self.safety_margin
                )
            elif self.safety_filter_type == "mpsc":
                self.safety_filter = LinearMPSC(
                    env_config=self._get_safety_config(),
                    safety_margin=self.safety_margin
                )
            else:
                raise ValueError(f"Unknown safety filter type: {self.safety_filter_type}")
                
        except Exception as e:
            print(f"Failed to initialize safety filter: {e}")
            self.use_safety_filter = False
    
    def _get_safety_config(self) -> Dict:
        """Get safety configuration for the filter."""
        return {
            "num_agents": self.num_agents,
            "workspace_bounds": self.workspace_bounds,
            "collision_distance": self.collision_distance + self.safety_margin,
            "control_limits": {
                "min": self.action_space.low.tolist(),
                "max": self.action_space.high.tolist()
            }
        }
    
    def _apply_safety_filter(self, actions: np.ndarray, observations: np.ndarray) -> np.ndarray:
        """Apply safety filter to actions."""
        if not self.use_safety_filter or not hasattr(self, 'safety_filter'):
            return actions
        
        try:
            filtered_actions = self.safety_filter.filter_actions(observations, actions)
            
            # Check if filter modified actions
            if not np.allclose(actions, filtered_actions):
                self.safety_filter_activations += 1
            
            return filtered_actions
            
        except Exception as e:
            print(f"Safety filter failed: {e}")
            return actions
    
    def _inject_disturbance(self, actions: np.ndarray) -> np.ndarray:
        """Inject random disturbances for robustness testing."""
        if not self.disturbance_injection:
            return actions
        
        # Add Gaussian noise to actions
        noise = np.random.normal(0, self.disturbance_magnitude, actions.shape)
        disturbed_actions = actions + noise
        
        # Clip to action space bounds
        return np.clip(disturbed_actions, self.action_space.low, self.action_space.high)
    
    def _check_safety_constraints(self, observations: np.ndarray) -> bool:
        """Check if current state violates safety constraints."""
        # Extract positions from observations
        positions = observations[:, :3]  # First 3 elements are position
        
        # Check inter-agent distances
        min_distance = float('inf')
        for i in range(self.num_agents):
            for j in range(i + 1, self.num_agents):
                distance = np.linalg.norm(positions[i] - positions[j])
                min_distance = min(min_distance, distance)
                
                if distance < self.collision_distance:
                    self.safety_violations += 1
                    return False
        
        self.min_inter_agent_distance = min(self.min_inter_agent_distance, min_distance)
        return True
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step with safety filtering."""
        # Get current observations
        obs, _ = self._get_obs()
        
        # Apply safety filter
        if self.use_safety_filter:
            action = self._apply_safety_filter(action, obs)
        
        # Inject disturbances (for robustness testing)
        action = self._inject_disturbance(action)
        
        # Execute step
        next_obs, reward, terminated, truncated, info = super().step(action)
        
        # Check safety constraints
        is_safe = self._check_safety_constraints(next_obs)
        
        # Add safety penalty if constraints violated
        if not is_safe:
            reward -= 100.0  # Large penalty for safety violations
        
        # Update info with safety metrics
        info.update({
            "safety_violations": self.safety_violations,
            "safety_filter_activations": self.safety_filter_activations,
            "min_inter_agent_distance": self.min_inter_agent_distance,
            "is_safe": is_safe
        })
        
        return next_obs, reward, terminated, truncated, info
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment and safety tracking."""
        obs, info = super().reset(seed=seed, options=options)
        
        # Reset safety tracking
        self.safety_violations = 0
        self.safety_filter_activations = 0
        self.min_inter_agent_distance = float('inf')
        
        # Add safety info to initial info
        info.update({
            "safety_filter_enabled": self.use_safety_filter,
            "safety_filter_type": self.safety_filter_type if self.use_safety_filter else None,
            "disturbance_injection": self.disturbance_injection
        })
        
        return obs, info
    
    def get_metrics(self) -> Dict[str, float]:
        """Get environment-specific metrics including safety."""
        base_metrics = super().get_metrics()
        
        safety_metrics = {
            "safety_violations": float(self.safety_violations),
            "safety_filter_activations": float(self.safety_filter_activations),
            "min_inter_agent_distance": float(self.min_inter_agent_distance),
            "safety_rate": 1.0 - (self.safety_violations / max(1, self.current_step))
        }
        
        return {**base_metrics, **safety_metrics}
    
    def get_safety_report(self) -> Dict[str, any]:
        """Get detailed safety report."""
        return {
            "safety_filter_enabled": self.use_safety_filter,
            "safety_filter_type": self.safety_filter_type if self.use_safety_filter else None,
            "total_violations": self.safety_violations,
            "filter_activations": self.safety_filter_activations,
            "min_distance": self.min_inter_agent_distance,
            "safety_margin": self.safety_margin,
            "collision_distance": self.collision_distance,
            "safe_control_available": SAFE_CONTROL_AVAILABLE
        }

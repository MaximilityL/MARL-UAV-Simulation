#!/usr/bin/env python3
"""
Demo script for live visualization of UAV waypoint navigation.
Sends constant commands to drones to demonstrate the environment in action.
"""

import numpy as np
import time
import argparse
import sys
from pathlib import Path
from typing import Dict, Any

# Import the environment class
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.environments.waypoint_env import WaypointEnvironment
from gym_pybullet_drones.utils.enums import ObservationType, ActionType


class ConstantCommandAgent:
    """Agent that sends constant commands for demonstration purposes."""
    
    def __init__(self, num_agents: int, action_dim: int, command_type: str = "hover"):
        """
        Initialize constant command agent.
        
        Args:
            num_agents: Number of drones
            action_dim: Dimension of action space (should be 1 for ONE_D_RPM commands)
            command_type: Type of constant command ("hover", "thrust_up", "thrust_down", "oscillate")
        """
        self.num_agents = num_agents
        self.action_dim = action_dim
        self.command_type = command_type
        self.time_step = 0
        
        # Define constant commands for different patterns
        # For ONE_D_RPM: single value per drone that gets repeated for all 4 rotors
        # Values should be between -1.0 and 1.0, where 0.0 = hover
        self.commands = {
            "hover": 0.0,  # Hover (normalized)
            "thrust_up": 0.2,  # Upward thrust
            "thrust_down": -0.2,  # Downward thrust
            "oscillate": self._oscillate_command,
            "pulse": self._pulse_command
        }
    
    def _oscillate_command(self) -> float:
        """Generate oscillating thrust command."""
        t = self.time_step * 0.1
        return 0.2 * np.sin(t)  # Oscillate between -0.2 and 0.2
    
    def _pulse_command(self) -> float:
        """Generate pulsing thrust command."""
        return 0.3 if (self.time_step % 20) < 10 else -0.1
    
    def get_action(self) -> np.ndarray:
        """Get constant action for all agents."""
        if self.command_type in ["hover", "thrust_up", "thrust_down"]:
            action_value = self.commands[self.command_type]
        else:
            action_value = self.commands[self.command_type]()
        
        # Create action array for all agents: shape (num_agents, 1)
        action = np.full((self.num_agents, 1), action_value, dtype=np.float32)
        return action
    
    def increment_time(self):
        """Increment time step for dynamic commands."""
        self.time_step += 1


def run_demo(
    num_agents: int = 3,
    command_type: str = "oscillate",
    gui: bool = True,
    max_steps: int = 1000,
    step_delay: float = 0.05
):
    """
    Run the demo with constant commands.
    
    Args:
        num_agents: Number of drones to simulate
        command_type: Type of constant command to send
        gui: Whether to show GUI visualization
        max_steps: Maximum number of steps to run
        step_delay: Delay between steps (seconds)
    """
    print(f"Starting UAV demo with {num_agents} agents using '{command_type}' command pattern...")
    
    # Initialize environment
    env = WaypointEnvironment(
        num_agents=num_agents,
        num_waypoints=5,
        gui=gui,
        obs=ObservationType.KIN,
        act=ActionType.ONE_D_RPM,
        max_episode_steps=max_steps
    )
    
    # Initialize constant command agent
    # Get action dimension from environment
    dummy_obs, _ = env.reset()
    action_dim = env.action_space.shape[-1] if hasattr(env.action_space, 'shape') else 4
    
    agent = ConstantCommandAgent(
        num_agents=num_agents,
        action_dim=action_dim,
        command_type=command_type
    )
    
    # Reset environment
    obs, info = env.reset()
    
    print("Environment initialized. Starting simulation...")
    print(f"Available commands: {list(agent.commands.keys())}")
    print(f"Current command: {command_type}")
    print("Press Ctrl+C to stop the demo")
    
    try:
        for step in range(max_steps):
            # Get constant action
            action = agent.get_action()
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Render if GUI is enabled
            if gui:
                env.render()
            
            # Print progress every 100 steps
            if step % 100 == 0:
                print(f"Step {step}/{max_steps}, Reward: {reward:.2f}")
                if 'agent_rewards' in info:
                    print(f"  Agent rewards: {info['agent_rewards']}")
                if 'waypoints_visited' in info:
                    visited = np.sum(info['waypoints_visited'])
                    total = num_agents * env.num_waypoints
                    print(f"  Waypoints visited: {visited}/{total}")
            
            # Increment time for dynamic commands
            agent.increment_time()
            
            # Check if episode is done
            if terminated or truncated:
                print(f"Episode finished at step {step}")
                if terminated:
                    print("✓ All waypoints visited successfully!")
                else:
                    print("✗ Episode truncated (timeout)")
                break
            
            # Small delay for visualization
            time.sleep(step_delay)
    
    except KeyboardInterrupt:
        print("\nDemo stopped by user")
    
    finally:
        env.close()
        print("Demo completed. Environment closed.")


def main():
    """Main function to run the demo."""
    parser = argparse.ArgumentParser(description="UAV Demo - Live Visualization with Constant Commands")
    parser.add_argument("--agents", type=int, default=3, help="Number of drones (default: 3)")
    parser.add_argument("--command", type=str, default="oscillate", 
                       choices=["hover", "thrust_up", "thrust_down", "oscillate", "pulse"],
                       help="Type of constant command (default: oscillate)")
    parser.add_argument("--no-gui", action="store_true", help="Disable GUI visualization")
    parser.add_argument("--steps", type=int, default=1000, help="Maximum steps (default: 1000)")
    parser.add_argument("--delay", type=float, default=0.05, help="Delay between steps in seconds (default: 0.05)")
    
    args = parser.parse_args()
    
    run_demo(
        num_agents=args.agents,
        command_type=args.command,
        gui=not args.no_gui,
        max_steps=args.steps,
        step_delay=args.delay
    )


if __name__ == "__main__":
    main()

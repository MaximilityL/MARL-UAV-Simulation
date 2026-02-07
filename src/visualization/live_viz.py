"""
Live visualization for real-time UAV simulation monitoring.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
import threading
import time
from typing import Dict, List, Any, Optional, Callable
from collections import deque
import queue


class LiveVisualizer:
    """Real-time visualization of UAV simulation."""
    
    def __init__(
        self,
        num_agents: int,
        update_interval: int = 100,  # milliseconds
        history_length: int = 500,
        figsize: tuple = (15, 10)
    ):
        """
        Initialize live visualizer.
        
        Args:
            num_agents: Number of UAVs to visualize
            update_interval: Update interval in milliseconds
            history_length: Length of trajectory history to display
            figsize: Figure size
        """
        self.num_agents = num_agents
        self.update_interval = update_interval
        self.history_length = history_length
        self.figsize = figsize
        
        # Data storage
        self.positions_history = [deque(maxlen=history_length) for _ in range(num_agents)]
        self.rewards_history = deque(maxlen=history_length)
        self.episode_count = 0
        self.current_step = 0
        
        # Waypoints
        self.waypoints = None
        self.current_waypoints = [0] * num_agents
        
        # Threading
        self.data_queue = queue.Queue()
        self.animation = None
        self.is_running = False
        
        # Setup figure
        self.setup_figure()
    
    def setup_figure(self):
        """Setup matplotlib figure and subplots."""
        self.fig = plt.figure(figsize=self.figsize)
        
        # 3D trajectory plot
        self.ax_3d = self.fig.add_subplot(221, projection='3d')
        self.ax_3d.set_xlabel('X (m)')
        self.ax_3d.set_ylabel('Y (m)')
        self.ax_3d.set_zlabel('Z (m)')
        self.ax_3d.set_title('3D Trajectories')
        
        # 2D top view
        self.ax_2d = self.fig.add_subplot(222)
        self.ax_2d.set_xlabel('X (m)')
        self.ax_2d.set_ylabel('Y (m)')
        self.ax_2d.set_title('Top View (XY)')
        self.ax_2d.set_aspect('equal')
        
        # Reward plot
        self.ax_reward = self.fig.add_subplot(223)
        self.ax_reward.set_xlabel('Episode')
        self.ax_reward.set_ylabel('Reward')
        self.ax_reward.set_title('Episode Rewards')
        
        # Metrics plot
        self.ax_metrics = self.fig.add_subplot(224)
        self.ax_metrics.set_xlabel('Episode')
        self.ax_metrics.set_ylabel('Value')
        self.ax_metrics.set_title('Performance Metrics')
        
        plt.tight_layout()
    
    def update_data(
        self,
        positions: np.ndarray,
        reward: float,
        episode: int,
        step: int,
        waypoints: Optional[np.ndarray] = None,
        current_waypoints: Optional[List[int]] = None,
        metrics: Optional[Dict[str, float]] = None
    ):
        """Update visualization data."""
        data = {
            'positions': positions.copy(),
            'reward': reward,
            'episode': episode,
            'step': step,
            'waypoints': waypoints.copy() if waypoints is not None else None,
            'current_waypoints': current_waypoints.copy() if current_waypoints is not None else None,
            'metrics': metrics.copy() if metrics is not None else {}
        }
        
        self.data_queue.put(data)
    
    def update_plots(self, frame):
        """Update all plots."""
        try:
            # Get all available data
            while not self.data_queue.empty():
                data = self.data_queue.get_nowait()
                
                # Update positions history
                for i in range(self.num_agents):
                    if i < len(data['positions']):
                        self.positions_history[i].append(data['positions'][i])
                
                # Update episode data
                self.episode_count = data['episode']
                self.current_step = data['step']
                
                # Update waypoints
                if data['waypoints'] is not None:
                    self.waypoints = data['waypoints']
                
                if data['current_waypoints'] is not None:
                    self.current_waypoints = data['current_waypoints']
                
                # Update rewards
                if len(self.rewards_history) == 0 or data['episode'] > self.rewards_history[-1][0]:
                    self.rewards_history.append((data['episode'], data['reward']))
            
            # Clear plots
            self.ax_3d.clear()
            self.ax_2d.clear()
            self.ax_reward.clear()
            self.ax_metrics.clear()
            
            # Re-setup labels
            self.ax_3d.set_xlabel('X (m)')
            self.ax_3d.set_ylabel('Y (m)')
            self.ax_3d.set_zlabel('Z (m)')
            self.ax_3d.set_title(f'3D Trajectories (Episode {self.episode_count}, Step {self.current_step})')
            
            self.ax_2d.set_xlabel('X (m)')
            self.ax_2d.set_ylabel('Y (m)')
            self.ax_2d.set_title('Top View (XY)')
            
            self.ax_reward.set_xlabel('Episode')
            self.ax_reward.set_ylabel('Reward')
            self.ax_reward.set_title('Episode Rewards')
            
            self.ax_metrics.set_xlabel('Episode')
            self.ax_metrics.set_ylabel('Value')
            self.ax_metrics.set_title('Performance Metrics')
            
            # Plot trajectories
            colors = plt.cm.tab10(np.linspace(0, 1, self.num_agents))
            
            for i in range(self.num_agents):
                if len(self.positions_history[i]) > 0:
                    trajectory = np.array(self.positions_history[i])
                    
                    # 3D trajectory
                    self.ax_3d.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2],
                                   color=colors[i], linewidth=2, label=f'Agent {i+1}')
                    
                    # Current position
                    self.ax_3d.scatter(trajectory[-1, 0], trajectory[-1, 1], trajectory[-1, 2],
                                      color=colors[i], s=100, marker='o', edgecolors='black')
                    
                    # 2D trajectory
                    self.ax_2d.plot(trajectory[:, 0], trajectory[:, 1],
                                   color=colors[i], linewidth=2, label=f'Agent {i+1}')
                    self.ax_2d.scatter(trajectory[-1, 0], trajectory[-1, 1],
                                      color=colors[i], s=100, marker='o', edgecolors='black')
            
            # Plot waypoints
            if self.waypoints is not None:
                self.ax_3d.scatter(self.waypoints[:, 0], self.waypoints[:, 1], self.waypoints[:, 2],
                                  color='red', s=200, marker='*', label='Waypoints',
                                  edgecolors='black', linewidth=2)
                self.ax_2d.scatter(self.waypoints[:, 0], self.waypoints[:, 1],
                                  color='red', s=200, marker='*', label='Waypoints',
                                  edgecolors='black', linewidth=2)
            
            # Plot current target waypoints
            if self.waypoints is not None:
                for i in range(self.num_agents):
                    if i < len(self.current_waypoints):
                        target_idx = self.current_waypoints[i]
                        if target_idx < len(self.waypoints):
                            target = self.waypoints[target_idx]
                            self.ax_3d.scatter(target[0], target[1], target[2],
                                              color=colors[i], s=150, marker='^', 
                                              edgecolors='black', linewidth=2, alpha=0.7)
                            self.ax_2d.scatter(target[0], target[1],
                                              color=colors[i], s=150, marker='^',
                                              edgecolors='black', linewidth=2, alpha=0.7)
            
            # Plot rewards
            if len(self.rewards_history) > 0:
                episodes, rewards = zip(*self.rewards_history)
                self.ax_reward.plot(episodes, rewards, 'b-', linewidth=2)
                self.ax_reward.scatter(episodes[-1], rewards[-1], color='red', s=100, zorder=5)
                
                # Add moving average
                if len(rewards) >= 10:
                    moving_avg = np.convolve(rewards, np.ones(10)/10, mode='valid')
                    ma_episodes = episodes[9:]
                    self.ax_reward.plot(ma_episodes, moving_avg, 'r--', linewidth=2, alpha=0.7)
            
            # Plot metrics
            if len(self.rewards_history) >= 10:
                episodes, rewards = zip(*self.rewards_history)
                
                # Success rate (assuming positive reward = success)
                success_rates = [1 if r > 0 else 0 for r in rewards]
                moving_success = np.convolve(success_rates, np.ones(10)/10, mode='valid')
                ma_episodes = episodes[9:]
                
                self.ax_metrics.plot(ma_episodes, moving_success, 'g-', linewidth=2, label='Success Rate')
                self.ax_metrics.set_ylim(0, 1)
                self.ax_metrics.legend()
            
            # Add legends
            if self.num_agents <= 5:  # Only show legend for small number of agents
                self.ax_3d.legend(loc='upper right')
                self.ax_2d.legend(loc='upper right')
            
            # Set equal aspect ratio for 2D plot
            if len(self.positions_history[0]) > 0:
                all_positions = np.concatenate([np.array(hist) for hist in self.positions_history if len(hist) > 0])
                if len(all_positions) > 0:
                    x_range = all_positions[:, 0].max() - all_positions[:, 0].min()
                    y_range = all_positions[:, 1].max() - all_positions[:, 1].min()
                    max_range = max(x_range, y_range)
                    
                    center_x = (all_positions[:, 0].max() + all_positions[:, 0].min()) / 2
                    center_y = (all_positions[:, 1].max() + all_positions[:, 1].min()) / 2
                    
                    self.ax_2d.set_xlim(center_x - max_range/2, center_x + max_range/2)
                    self.ax_2d.set_ylim(center_y - max_range/2, center_y + max_range/2)
            
            plt.tight_layout()
            
        except queue.Empty:
            pass
        except Exception as e:
            print(f"Visualization error: {e}")
    
    def start(self):
        """Start live visualization."""
        if self.is_running:
            return
        
        self.is_running = True
        self.animation = FuncAnimation(
            self.fig, self.update_plots, interval=self.update_interval, blit=False
        )
        plt.show(block=False)
        print("Live visualization started")
    
    def stop(self):
        """Stop live visualization."""
        if self.animation:
            self.animation.event_source.stop()
        self.is_running = False
        print("Live visualization stopped")
    
    def save_frame(self, filename: str):
        """Save current frame to file."""
        self.fig.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Frame saved to {filename}")
    
    def reset(self):
        """Reset visualization data."""
        for i in range(self.num_agents):
            self.positions_history[i].clear()
        self.rewards_history.clear()
        self.episode_count = 0
        self.current_step = 0
        self.waypoints = None
        self.current_waypoints = [0] * self.num_agents
        
        # Clear plots
        self.ax_3d.clear()
        self.ax_2d.clear()
        self.ax_reward.clear()
        self.ax_metrics.clear()
        
        # Re-setup labels
        self.ax_3d.set_xlabel('X (m)')
        self.ax_3d.set_ylabel('Y (m)')
        self.ax_3d.set_zlabel('Z (m)')
        self.ax_3d.set_title('3D Trajectories')
        
        self.ax_2d.set_xlabel('X (m)')
        self.ax_2d.set_ylabel('Y (m)')
        self.ax_2d.set_title('Top View (XY)')
        
        self.ax_reward.set_xlabel('Episode')
        self.ax_reward.set_ylabel('Reward')
        self.ax_reward.set_title('Episode Rewards')
        
        self.ax_metrics.set_xlabel('Episode')
        self.ax_metrics.set_ylabel('Value')
        self.ax_metrics.set_title('Performance Metrics')


class SimpleLiveVisualizer:
    """Simplified live visualizer for basic monitoring."""
    
    def __init__(self, update_interval: int = 1000):
        self.update_interval = update_interval
        self.fig, (self.ax_reward, self.ax_metrics) = plt.subplots(1, 2, figsize=(12, 4))
        self.rewards = []
        self.episodes = []
        self.animation = None
    
    def update(self, episode: int, reward: float, metrics: Dict[str, float] = None):
        """Update with new episode data."""
        self.episodes.append(episode)
        self.rewards.append(reward)
    
    def animate(self, frame):
        """Animation update function."""
        self.ax_reward.clear()
        self.ax_metrics.clear()
        
        if self.rewards:
            # Plot rewards
            self.ax_reward.plot(self.episodes, self.rewards, 'b-', linewidth=2)
            self.ax_reward.scatter(self.episodes[-1], self.rewards[-1], color='red', s=100)
            self.ax_reward.set_xlabel('Episode')
            self.ax_reward.set_ylabel('Reward')
            self.ax_reward.set_title('Episode Rewards')
            self.ax_reward.grid(True, alpha=0.3)
            
            # Plot moving average
            if len(self.rewards) >= 10:
                moving_avg = np.convolve(self.rewards, np.ones(10)/10, mode='valid')
                ma_episodes = self.episodes[9:]
                self.ax_reward.plot(ma_episodes, moving_avg, 'r--', linewidth=2, alpha=0.7)
            
            # Plot success rate
            success_rates = [1 if r > 0 else 0 for r in self.rewards]
            if len(success_rates) >= 10:
                moving_success = np.convolve(success_rates, np.ones(10)/10, mode='valid')
                ma_episodes = self.episodes[9:]
                self.ax_metrics.plot(ma_episodes, moving_success, 'g-', linewidth=2)
                self.ax_metrics.set_xlabel('Episode')
                self.ax_metrics.set_ylabel('Success Rate')
                self.ax_metrics.set_title('Success Rate (Moving Avg)')
                self.ax_metrics.set_ylim(0, 1)
                self.ax_metrics.grid(True, alpha=0.3)
    
    def start(self):
        """Start visualization."""
        self.animation = FuncAnimation(
            self.fig, self.animate, interval=self.update_interval, blit=False
        )
        plt.show()
    
    def stop(self):
        """Stop visualization."""
        if self.animation:
            self.animation.event_source.stop()

"""
Plotting utilities for UAV simulation visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path


class Plotter:
    """Base plotting class with common utilities."""
    
    def __init__(self, style: str = "seaborn-v0_8", figsize: Tuple[int, int] = (10, 6)):
        self.style = style
        self.figsize = figsize
        self.setup_style()
    
    def setup_style(self):
        """Setup matplotlib style."""
        try:
            plt.style.use(self.style)
        except:
            plt.style.use('default')
        
        sns.set_palette("husl")
        plt.rcParams['figure.figsize'] = self.figsize
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 12
        plt.rcParams['axes.labelsize'] = 10
        plt.rcParams['xtick.labelsize'] = 9
        plt.rcParams['ytick.labelsize'] = 9
        plt.rcParams['legend.fontsize'] = 9
    
    def save_plot(self, fig: plt.Figure, filename: str, dpi: int = 300):
        """Save plot to file."""
        fig.savefig(filename, dpi=dpi, bbox_inches='tight')
        plt.close(fig)


class TrajectoryPlotter(Plotter):
    """Specialized plotter for UAV trajectories."""
    
    def plot_3d_trajectories(
        self,
        trajectories: List[np.ndarray],
        waypoints: Optional[np.ndarray] = None,
        agent_labels: Optional[List[str]] = None,
        title: str = "UAV Trajectories",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot 3D trajectories for multiple agents."""
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(trajectories)))
        
        # Plot trajectories
        for i, (trajectory, color) in enumerate(zip(trajectories, colors)):
            if len(trajectory) > 0:
                label = agent_labels[i] if agent_labels else f"Agent {i+1}"
                ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2],
                       color=color, linewidth=2, label=label, alpha=0.8)
                
                # Mark start and end points
                ax.scatter(trajectory[0, 0], trajectory[0, 1], trajectory[0, 2],
                          color=color, s=100, marker='o', edgecolors='black', linewidth=2)
                ax.scatter(trajectory[-1, 0], trajectory[-1, 1], trajectory[-1, 2],
                          color=color, s=100, marker='s', edgecolors='black', linewidth=2)
        
        # Plot waypoints if provided
        if waypoints is not None:
            ax.scatter(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
                      color='red', s=200, marker='*', label='Waypoints', 
                      edgecolors='black', linewidth=2)
        
        # Formatting
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Set equal aspect ratio
        max_range = max([
            ax.get_xlim()[1] - ax.get_xlim()[0],
            ax.get_ylim()[1] - ax.get_ylim()[0],
            ax.get_zlim()[1] - ax.get_zlim()[0]
        ])
        mid_x = (ax.get_xlim()[0] + ax.get_xlim()[1]) * 0.5
        mid_y = (ax.get_ylim()[0] + ax.get_ylim()[1]) * 0.5
        mid_z = (ax.get_zlim()[0] + ax.get_zlim()[1]) * 0.5
        ax.set_xlim(mid_x - max_range/2, mid_x + max_range/2)
        ax.set_ylim(mid_y - max_range/2, mid_y + max_range/2)
        ax.set_zlim(mid_z - max_range/2, mid_z + max_range/2)
        
        if save_path:
            self.save_plot(fig, save_path)
        
        return fig
    
    def plot_2d_trajectories(
        self,
        trajectories: List[np.ndarray],
        waypoints: Optional[np.ndarray] = None,
        plane: str = "xy",  # "xy", "xz", or "yz"
        agent_labels: Optional[List[str]] = None,
        title: str = "UAV Trajectories (2D)",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot 2D trajectories on specified plane."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(trajectories)))
        
        # Select axes based on plane
        if plane == "xy":
            x_idx, y_idx = 0, 1
            xlabel, ylabel = 'X (m)', 'Y (m)'
        elif plane == "xz":
            x_idx, y_idx = 0, 2
            xlabel, ylabel = 'X (m)', 'Z (m)'
        else:  # "yz"
            x_idx, y_idx = 1, 2
            xlabel, ylabel = 'Y (m)', 'Z (m)'
        
        # Plot trajectories
        for i, (trajectory, color) in enumerate(zip(trajectories, colors)):
            if len(trajectory) > 0:
                label = agent_labels[i] if agent_labels else f"Agent {i+1}"
                ax.plot(trajectory[:, x_idx], trajectory[:, y_idx],
                       color=color, linewidth=2, label=label, alpha=0.8)
                
                # Mark start and end points
                ax.scatter(trajectory[0, x_idx], trajectory[0, y_idx],
                          color=color, s=100, marker='o', edgecolors='black', linewidth=2)
                ax.scatter(trajectory[-1, x_idx], trajectory[-1, y_idx],
                          color=color, s=100, marker='s', edgecolors='black', linewidth=2)
        
        # Plot waypoints if provided
        if waypoints is not None:
            ax.scatter(waypoints[:, x_idx], waypoints[:, y_idx],
                      color='red', s=200, marker='*', label='Waypoints',
                      edgecolors='black', linewidth=2)
        
        # Formatting
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='box')
        
        if save_path:
            self.save_plot(fig, save_path)
        
        return fig


class MetricsPlotter(Plotter):
    """Plotter for training and evaluation metrics."""
    
    def plot_learning_curves(
        self,
        metrics_data: Dict[str, List[float]],
        window_size: int = 100,
        title: str = "Learning Curves",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot learning curves with moving averages."""
        fig, axes = plt.subplots(len(metrics_data), 1, figsize=(12, 3*len(metrics_data)))
        if len(metrics_data) == 1:
            axes = [axes]
        
        for i, (metric_name, values) in enumerate(metrics_data.items()):
            if not values:
                continue
            
            episodes = range(len(values))
            
            # Plot raw data
            axes[i].plot(episodes, values, alpha=0.3, color='blue', label='Raw')
            
            # Plot moving average
            if len(values) >= window_size:
                moving_avg = pd.Series(values).rolling(window=window_size).mean()
                axes[i].plot(episodes, moving_avg, color='red', linewidth=2, 
                           label=f'Moving Avg ({window_size})')
            
            axes[i].set_xlabel('Episode')
            axes[i].set_ylabel(metric_name.replace('_', ' ').title())
            axes[i].set_title(f'{metric_name.replace("_", " ").title()} Over Time')
            axes[i].grid(True, alpha=0.3)
            axes[i].legend()
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            self.save_plot(fig, save_path)
        
        return fig
    
    def plot_reward_distribution(
        self,
        rewards: List[float],
        bins: int = 50,
        title: str = "Reward Distribution",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot reward distribution histogram."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Histogram
        ax1.hist(rewards, bins=bins, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.set_xlabel('Reward')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Reward Distribution')
        ax1.grid(True, alpha=0.3)
        
        # Box plot
        ax2.boxplot(rewards, vert=True, patch_artist=True,
                   boxprops=dict(facecolor='lightblue', alpha=0.7))
        ax2.set_ylabel('Reward')
        ax2.set_title('Reward Box Plot')
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            self.save_plot(fig, save_path)
        
        return fig
    
    def plot_success_rate(
        self,
        episodes: List[int],
        success_rates: List[float],
        window_size: int = 50,
        title: str = "Success Rate Over Time",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot success rate over episodes."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot raw data
        ax.plot(episodes, success_rates, alpha=0.3, color='green', label='Raw')
        
        # Plot moving average
        if len(success_rates) >= window_size:
            moving_avg = pd.Series(success_rates).rolling(window=window_size).mean()
            ax.plot(episodes, moving_avg, color='darkgreen', linewidth=2,
                   label=f'Moving Avg ({window_size})')
        
        # Add reference lines
        ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.7, label='50%')
        ax.axhline(y=0.8, color='red', linestyle='--', alpha=0.7, label='80%')
        ax.axhline(y=0.95, color='purple', linestyle='--', alpha=0.7, label='95%')
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Success Rate')
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        if save_path:
            self.save_plot(fig, save_path)
        
        return fig
    
    def plot_comparison(
        self,
        comparison_data: Dict[str, Dict[str, List[float]]],
        metrics: List[str],
        title: str = "Model Comparison",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Compare multiple models across different metrics."""
        fig, axes = plt.subplots(1, len(metrics), figsize=(5*len(metrics), 5))
        if len(metrics) == 1:
            axes = [axes]
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(comparison_data)))
        
        for i, metric in enumerate(metrics):
            for j, (model_name, model_data) in enumerate(comparison_data.items()):
                if metric in model_data and model_data[metric]:
                    values = model_data[metric]
                    episodes = range(len(values))
                    axes[i].plot(episodes, values, color=colors[j], 
                               linewidth=2, label=model_name, alpha=0.8)
            
            axes[i].set_xlabel('Episode')
            axes[i].set_ylabel(metric.replace('_', ' ').title())
            axes[i].set_title(f'{metric.replace("_", " ").title()} Comparison')
            axes[i].grid(True, alpha=0.3)
            axes[i].legend()
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            self.save_plot(fig, save_path)
        
        return fig
    
    def plot_heatmap(
        self,
        data: np.ndarray,
        x_labels: Optional[List[str]] = None,
        y_labels: Optional[List[str]] = None,
        title: str = "Heatmap",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot heatmap for 2D data."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        sns.heatmap(data, annot=True, cmap='viridis', ax=ax,
                   xticklabels=x_labels, yticklabels=y_labels)
        
        ax.set_title(title)
        
        if save_path:
            self.save_plot(fig, save_path)
        
        return fig

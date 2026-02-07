"""
Data utilities for logging and metrics tracking.
"""

import numpy as np
import pandas as pd
import json
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from collections import defaultdict, deque
import matplotlib.pyplot as plt


class DataLogger:
    """Comprehensive data logger for experiments."""
    
    def __init__(self, log_dir: str, experiment_name: str = "experiment"):
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Data storage
        self.episode_data: List[Dict[str, Any]] = []
        self.step_data: List[Dict[str, Any]] = []
        self.metrics_history: Dict[str, List[float]] = defaultdict(list)
        
        # File paths
        self.episode_file = self.log_dir / f"{experiment_name}_episodes.json"
        self.step_file = self.log_dir / f"{experiment_name}_steps.json"
        self.metrics_file = self.log_dir / f"{experiment_name}_metrics.pkl"
    
    def log_episode(self, episode: int, data: Dict[str, Any]) -> None:
        """Log episode data."""
        entry = {
            "episode": episode,
            "timestamp": pd.Timestamp.now().isoformat(),
            **data
        }
        self.episode_data.append(entry)
        
        # Update metrics history
        for key, value in data.items():
            if isinstance(value, (int, float)):
                self.metrics_history[key].append(value)
        
        # Periodic save
        if episode % 100 == 0:
            self.save_episodes()
    
    def log_step(self, episode: int, step: int, data: Dict[str, Any]) -> None:
        """Log step data."""
        entry = {
            "episode": episode,
            "step": step,
            "timestamp": pd.Timestamp.now().isoformat(),
            **data
        }
        self.step_data.append(entry)
        
        # Periodic save
        if len(self.step_data) % 1000 == 0:
            self.save_steps()
    
    def save_episodes(self) -> None:
        """Save episode data to file."""
        with open(self.episode_file, 'w') as f:
            json.dump(self.episode_data, f, indent=2)
    
    def save_steps(self) -> None:
        """Save step data to file."""
        with open(self.step_file, 'w') as f:
            json.dump(self.step_data, f, indent=2)
    
    def save_metrics(self) -> None:
        """Save metrics history to file."""
        with open(self.metrics_file, 'wb') as f:
            pickle.dump(dict(self.metrics_history), f)
    
    def save_all(self) -> None:
        """Save all data."""
        self.save_episodes()
        self.save_steps()
        self.save_metrics()
    
    def get_episode_dataframe(self) -> pd.DataFrame:
        """Get episode data as pandas DataFrame."""
        return pd.DataFrame(self.episode_data)
    
    def get_metrics_dataframe(self) -> pd.DataFrame:
        """Get metrics history as pandas DataFrame."""
        return pd.DataFrame(self.metrics_history)
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics."""
        if not self.episode_data:
            return {}
        
        df = self.get_episode_dataframe()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        summary = {}
        for col in numeric_cols:
            if col != "episode":
                summary[col] = {
                    "mean": float(df[col].mean()),
                    "std": float(df[col].std()),
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                    "count": int(df[col].count())
                }
        
        return summary


class MetricsTracker:
    """Real-time metrics tracking with rolling averages."""
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.metrics: Dict[str, deque] = defaultdict(lambda: deque(maxlen=window_size))
        self.episode_count = 0
    
    def update(self, metrics: Dict[str, Union[float, int]]) -> None:
        """Update metrics with new values."""
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.metrics[key].append(value)
        
        self.episode_count += 1
    
    def get_average(self, metric: str) -> float:
        """Get rolling average for metric."""
        if metric not in self.metrics or not self.metrics[metric]:
            return 0.0
        return np.mean(self.metrics[metric])
    
    def get_latest(self, metric: str) -> float:
        """Get latest value for metric."""
        if metric not in self.metrics or not self.metrics[metric]:
            return 0.0
        return self.metrics[metric][-1]
    
    def get_all_averages(self) -> Dict[str, float]:
        """Get rolling averages for all metrics."""
        return {key: self.get_average(key) for key in self.metrics.keys()}
    
    def get_summary(self) -> Dict[str, Any]:
        """Get metrics summary."""
        summary = {
            "episode_count": self.episode_count,
            "window_size": self.window_size,
            "metrics": {}
        }
        
        for key in self.metrics.keys():
            if self.metrics[key]:
                values = list(self.metrics[key])
                summary["metrics"][key] = {
                    "latest": values[-1],
                    "average": np.mean(values),
                    "std": np.std(values),
                    "min": np.min(values),
                    "max": np.max(values)
                }
        
        return summary


class TrajectoryLogger:
    """Logger for agent trajectories."""
    
    def __init__(self, log_dir: str, num_agents: int):
        self.log_dir = Path(log_dir)
        self.num_agents = num_agents
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.trajectories: List[List[np.ndarray]] = [[] for _ in range(num_agents)]
        self.current_episode = 0
    
    def add_position(self, agent_id: int, position: np.ndarray) -> None:
        """Add position for agent."""
        if 0 <= agent_id < self.num_agents:
            self.trajectories[agent_id].append(position.copy())
    
    def new_episode(self) -> None:
        """Start new episode."""
        self.current_episode += 1
        # Save previous episode trajectories
        if self.current_episode > 1:
            self.save_episode(self.current_episode - 1)
        
        # Reset trajectories
        self.trajectories = [[] for _ in range(self.num_agents)]
    
    def save_episode(self, episode: int) -> None:
        """Save episode trajectories."""
        episode_dir = self.log_dir / f"episode_{episode}"
        episode_dir.mkdir(exist_ok=True)
        
        for agent_id, trajectory in enumerate(self.trajectories):
            if trajectory:
                trajectory_array = np.array(trajectory)
                np.save(episode_dir / f"agent_{agent_id}_trajectory.npy", trajectory_array)
    
    def load_episode(self, episode: int) -> List[np.ndarray]:
        """Load episode trajectories."""
        episode_dir = self.log_dir / f"episode_{episode}"
        trajectories = []
        
        for agent_id in range(self.num_agents):
            trajectory_file = episode_dir / f"agent_{agent_id}_trajectory.npy"
            if trajectory_file.exists():
                trajectory = np.load(trajectory_file)
                trajectories.append(trajectory)
            else:
                trajectories.append(np.array([]))
        
        return trajectories
    
    def save_all(self) -> None:
        """Save all episode trajectories."""
        for episode in range(1, self.current_episode + 1):
            self.save_episode(episode)


class ExperimentLogger:
    """High-level experiment logger combining all logging functionality."""
    
    def __init__(self, experiment_dir: str, experiment_name: str):
        self.experiment_dir = Path(experiment_dir)
        self.experiment_name = experiment_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize sub-loggers
        self.data_logger = DataLogger(experiment_dir, experiment_name)
        self.metrics_tracker = MetricsTracker()
        
        # Experiment metadata
        self.metadata = {
            "name": experiment_name,
            "start_time": pd.Timestamp.now().isoformat(),
            "directory": str(self.experiment_dir)
        }
        
        # Save metadata
        with open(self.experiment_dir / "metadata.json", 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def log_episode(self, episode: int, data: Dict[str, Any]) -> None:
        """Log episode data."""
        self.data_logger.log_episode(episode, data)
        self.metrics_tracker.update(data)
    
    def log_step(self, episode: int, step: int, data: Dict[str, Any]) -> None:
        """Log step data."""
        self.data_logger.log_step(episode, step, data)
    
    def get_current_metrics(self) -> Dict[str, float]:
        """Get current rolling metrics."""
        return self.metrics_tracker.get_all_averages()
    
    def finish_experiment(self) -> None:
        """Finish experiment and save all data."""
        self.metadata["end_time"] = pd.Timestamp.now().isoformat()
        self.metadata["total_episodes"] = len(self.data_logger.episode_data)
        
        # Save final metadata
        with open(self.experiment_dir / "metadata.json", 'w') as f:
            json.dump(self.metadata, f, indent=2)
        
        # Save all data
        self.data_logger.save_all()
        
        # Save summary
        summary = self.data_logger.get_summary_stats()
        with open(self.experiment_dir / "summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Experiment '{self.experiment_name}' completed. Data saved to: {self.experiment_dir}")


def load_experiment_data(experiment_dir: str) -> Dict[str, Any]:
    """Load experiment data from directory."""
    exp_dir = Path(experiment_dir)
    
    if not exp_dir.exists():
        raise FileNotFoundError(f"Experiment directory not found: {experiment_dir}")
    
    data = {}
    
    # Load metadata
    metadata_file = exp_dir / "metadata.json"
    if metadata_file.exists():
        with open(metadata_file, 'r') as f:
            data["metadata"] = json.load(f)
    
    # Load episode data
    episode_files = list(exp_dir.glob("*_episodes.json"))
    if episode_files:
        with open(episode_files[0], 'r') as f:
            data["episodes"] = json.load(f)
    
    # Load summary
    summary_file = exp_dir / "summary.json"
    if summary_file.exists():
        with open(summary_file, 'r') as f:
            data["summary"] = json.load(f)
    
    return data


def compare_experiments(exp_dirs: List[str]) -> pd.DataFrame:
    """Compare multiple experiments."""
    comparison_data = []
    
    for exp_dir in exp_dirs:
        try:
            data = load_experiment_data(exp_dir)
            
            if "summary" in data:
                row = {"experiment": Path(exp_dir).name}
                
                # Flatten summary statistics
                for metric, stats in data["summary"].items():
                    if isinstance(stats, dict):
                        for stat_name, value in stats.items():
                            row[f"{metric}_{stat_name}"] = value
                    else:
                        row[metric] = stats
                
                comparison_data.append(row)
                
        except Exception as e:
            print(f"Failed to load experiment {exp_dir}: {e}")
    
    return pd.DataFrame(comparison_data)

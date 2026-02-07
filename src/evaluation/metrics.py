"""
Comprehensive metrics calculation for UAV simulation evaluation.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict
import math


@dataclass
class PerformanceMetrics:
    """Container for performance metrics."""
    # Basic metrics
    total_episodes: int
    total_steps: int
    success_rate: float
    failure_rate: float
    
    # Reward metrics
    avg_reward: float
    std_reward: float
    min_reward: float
    max_reward: float
    median_reward: float
    
    # Efficiency metrics
    avg_episode_length: float
    avg_steps_per_waypoint: float
    path_efficiency: float
    
    # Safety metrics
    collision_rate: float
    min_inter_agent_distance: float
    safety_violations: int
    
    # Learning metrics
    convergence_episode: Optional[int]
    stability_score: float
    
    # Multi-agent specific
    coordination_score: float
    formation_quality: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class MetricsCalculator:
    """Advanced metrics calculator for UAV simulation."""
    
    def __init__(self):
        self.episode_data: List[Dict[str, Any]] = []
        self.trajectory_data: List[List[np.ndarray]] = []
        
    def add_episode_data(self, episode_data: Dict[str, Any]) -> None:
        """Add episode data for metrics calculation."""
        self.episode_data.append(episode_data)
        
        # Extract trajectory data if available
        if 'trajectories' in episode_data:
            self.trajectory_data.append(episode_data['trajectories'])
    
    def calculate_basic_metrics(self) -> Dict[str, float]:
        """Calculate basic performance metrics."""
        if not self.episode_data:
            return {}
        
        rewards = [ep.get('reward', 0) for ep in self.episode_data]
        lengths = [ep.get('length', 0) for ep in self.episode_data]
        successes = [ep.get('success', False) for ep in self.episode_data]
        
        metrics = {
            'total_episodes': len(self.episode_data),
            'total_steps': sum(lengths),
            'success_rate': sum(successes) / len(successes),
            'failure_rate': 1 - (sum(successes) / len(successes)),
            'avg_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'min_reward': np.min(rewards),
            'max_reward': np.max(rewards),
            'median_reward': np.median(rewards),
            'avg_episode_length': np.mean(lengths)
        }
        
        return metrics
    
    def calculate_efficiency_metrics(self) -> Dict[str, float]:
        """Calculate efficiency-related metrics."""
        if not self.episode_data:
            return {}
        
        metrics = {}
        
        # Steps per waypoint
        steps_per_waypoint = []
        path_efficiencies = []
        
        for ep in self.episode_data:
            num_waypoints = ep.get('num_waypoints', 1)
            length = ep.get('length', 0)
            
            if num_waypoints > 0:
                steps_per_waypoint.append(length / num_waypoints)
            
            # Path efficiency (straight-line vs actual path)
            if 'trajectories' in ep and 'waypoints' in ep:
                efficiency = self._calculate_path_efficiency(
                    ep['trajectories'], ep['waypoints']
                )
                path_efficiencies.append(efficiency)
        
        if steps_per_waypoint:
            metrics['avg_steps_per_waypoint'] = np.mean(steps_per_waypoint)
        
        if path_efficiencies:
            metrics['path_efficiency'] = np.mean(path_efficiencies)
        
        return metrics
    
    def calculate_safety_metrics(self) -> Dict[str, float]:
        """Calculate safety-related metrics."""
        if not self.episode_data:
            return {}
        
        collision_count = 0
        min_distances = []
        safety_violations = 0
        
        for ep in self.episode_data:
            # Collision count
            if 'collision' in ep:
                collision_count += 1 if ep['collision'] else 0
            
            # Minimum inter-agent distance
            if 'min_inter_agent_distance' in ep:
                min_distances.append(ep['min_inter_agent_distance'])
            
            # Safety violations
            if 'safety_violations' in ep:
                safety_violations += ep['safety_violations']
        
        metrics = {
            'collision_rate': collision_count / len(self.episode_data),
            'safety_violations': safety_violations
        }
        
        if min_distances:
            metrics['min_inter_agent_distance'] = np.min(min_distances)
        
        return metrics
    
    def calculate_learning_metrics(self) -> Dict[str, float]:
        """Calculate learning-related metrics."""
        if len(self.episode_data) < 10:
            return {}
        
        rewards = [ep.get('reward', 0) for ep in self.episode_data]
        
        # Convergence episode (when performance stabilizes)
        convergence_episode = self._find_convergence_point(rewards)
        
        # Stability score (variance in recent episodes)
        stability_score = self._calculate_stability_score(rewards)
        
        metrics = {
            'convergence_episode': convergence_episode,
            'stability_score': stability_score
        }
        
        return metrics
    
    def calculate_multi_agent_metrics(self) -> Dict[str, float]:
        """Calculate multi-agent specific metrics."""
        if not self.episode_data:
            return {}
        
        coordination_scores = []
        formation_qualities = []
        
        for ep in self.episode_data:
            # Coordination score
            if 'agent_rewards' in ep:
                coordination = self._calculate_coordination_score(ep['agent_rewards'])
                coordination_scores.append(coordination)
            
            # Formation quality
            if 'trajectories' in ep:
                formation = self._calculate_formation_quality(ep['trajectories'])
                formation_qualities.append(formation)
        
        metrics = {}
        if coordination_scores:
            metrics['coordination_score'] = np.mean(coordination_scores)
        
        if formation_qualities:
            metrics['formation_quality'] = np.mean(formation_qualities)
        
        return metrics
    
    def calculate_comprehensive_metrics(self) -> PerformanceMetrics:
        """Calculate all metrics and return PerformanceMetrics object."""
        basic = self.calculate_basic_metrics()
        efficiency = self.calculate_efficiency_metrics()
        safety = self.calculate_safety_metrics()
        learning = self.calculate_learning_metrics()
        multi_agent = self.calculate_multi_agent_metrics()
        
        # Combine all metrics
        all_metrics = {**basic, **efficiency, **safety, **learning, **multi_agent}
        
        # Create PerformanceMetrics object
        return PerformanceMetrics(
            total_episodes=all_metrics.get('total_episodes', 0),
            total_steps=all_metrics.get('total_steps', 0),
            success_rate=all_metrics.get('success_rate', 0.0),
            failure_rate=all_metrics.get('failure_rate', 0.0),
            avg_reward=all_metrics.get('avg_reward', 0.0),
            std_reward=all_metrics.get('std_reward', 0.0),
            min_reward=all_metrics.get('min_reward', 0.0),
            max_reward=all_metrics.get('max_reward', 0.0),
            median_reward=all_metrics.get('median_reward', 0.0),
            avg_episode_length=all_metrics.get('avg_episode_length', 0.0),
            avg_steps_per_waypoint=all_metrics.get('avg_steps_per_waypoint', 0.0),
            path_efficiency=all_metrics.get('path_efficiency', 0.0),
            collision_rate=all_metrics.get('collision_rate', 0.0),
            min_inter_agent_distance=all_metrics.get('min_inter_agent_distance', 0.0),
            safety_violations=all_metrics.get('safety_violations', 0),
            convergence_episode=all_metrics.get('convergence_episode'),
            stability_score=all_metrics.get('stability_score', 0.0),
            coordination_score=all_metrics.get('coordination_score', 0.0),
            formation_quality=all_metrics.get('formation_quality', 0.0)
        )
    
    def _calculate_path_efficiency(self, trajectories: List[np.ndarray], waypoints: np.ndarray) -> float:
        """Calculate path efficiency ratio."""
        if not trajectories or len(waypoints) < 2:
            return 0.0
        
        total_actual_distance = 0
        total_optimal_distance = 0
        
        for trajectory in trajectories:
            if len(trajectory) < 2:
                continue
            
            # Actual path length
            for i in range(1, len(trajectory)):
                total_actual_distance += np.linalg.norm(trajectory[i] - trajectory[i-1])
        
        # Optimal path length (straight line between waypoints)
        for i in range(1, len(waypoints)):
            total_optimal_distance += np.linalg.norm(waypoints[i] - waypoints[i-1])
        
        if total_optimal_distance == 0:
            return 0.0
        
        return total_optimal_distance / total_actual_distance
    
    def _find_convergence_point(self, rewards: List[float], window_size: int = 50, threshold: float = 0.1) -> Optional[int]:
        """Find episode where learning converges."""
        if len(rewards) < window_size * 2:
            return None
        
        for i in range(window_size, len(rewards) - window_size):
            window = rewards[i:i+window_size]
            if np.std(window) < threshold:
                return i
        
        return None
    
    def _calculate_stability_score(self, rewards: List[float], recent_episodes: int = 100) -> float:
        """Calculate stability score based on recent performance variance."""
        if len(rewards) < recent_episodes:
            return 0.0
        
        recent_rewards = rewards[-recent_episodes:]
        return 1.0 / (1.0 + np.var(recent_rewards))
    
    def _calculate_coordination_score(self, agent_rewards: List[float]) -> float:
        """Calculate coordination score based on reward distribution."""
        if not agent_rewards:
            return 0.0
        
        # Higher score when rewards are balanced (low variance)
        return 1.0 / (1.0 + np.var(agent_rewards))
    
    def _calculate_formation_quality(self, trajectories: List[np.ndarray]) -> float:
        """Calculate formation quality based on inter-agent distances."""
        if len(trajectories) < 2:
            return 0.0
        
        formation_scores = []
        
        # Check formation at each time step
        min_length = min(len(traj) for traj in trajectories)
        
        for t in range(min_length):
            positions = [traj[t] for traj in trajectories]
            
            # Calculate pairwise distances
            distances = []
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    distances.append(np.linalg.norm(positions[i] - positions[j]))
            
            if distances:
                # Formation quality based on distance consistency
                formation_scores.append(1.0 / (1.0 + np.std(distances)))
        
        return np.mean(formation_scores) if formation_scores else 0.0
    
    def generate_report(self) -> str:
        """Generate comprehensive metrics report."""
        metrics = self.calculate_comprehensive_metrics()
        
        report = f"""
Performance Evaluation Report
{'=' * 50}

Basic Performance:
- Total Episodes: {metrics.total_episodes}
- Success Rate: {metrics.success_rate:.3f} ({metrics.success_rate*100:.1f}%)
- Average Reward: {metrics.avg_reward:.3f} ± {metrics.std_reward:.3f}
- Reward Range: [{metrics.min_reward:.3f}, {metrics.max_reward:.3f}]

Efficiency Metrics:
- Average Episode Length: {metrics.avg_episode_length:.1f} steps
- Steps per Waypoint: {metrics.avg_steps_per_waypoint:.1f}
- Path Efficiency: {metrics.path_efficiency:.3f}

Safety Metrics:
- Collision Rate: {metrics.collision_rate:.3f} ({metrics.collision_rate*100:.1f}%)
- Minimum Inter-Agent Distance: {metrics.min_inter_agent_distance:.3f}m
- Safety Violations: {metrics.safety_violations}

Learning Metrics:
- Convergence Episode: {metrics.convergence_episode if metrics.convergence_episode else 'Not converged'}
- Stability Score: {metrics.stability_score:.3f}

Multi-Agent Metrics:
- Coordination Score: {metrics.coordination_score:.3f}
- Formation Quality: {metrics.formation_quality:.3f}

Overall Assessment:
"""
        
        # Overall assessment
        if metrics.success_rate > 0.8:
            report += "EXCELLENT - High success rate with good performance\n"
        elif metrics.success_rate > 0.6:
            report += "GOOD - Decent success rate with room for improvement\n"
        elif metrics.success_rate > 0.4:
            report += "FAIR - Moderate success rate, needs optimization\n"
        else:
            report += "POOR - Low success rate, requires significant improvement\n"
        
        if metrics.collision_rate < 0.1:
            report += "EXCELLENT safety performance\n"
        elif metrics.collision_rate < 0.3:
            report += "GOOD safety performance\n"
        else:
            report += "POOR safety performance - high collision rate\n"
        
        return report
    
    def export_metrics(self, filename: str, format: str = 'json') -> None:
        """Export metrics to file."""
        metrics = self.calculate_comprehensive_metrics()
        
        if format.lower() == 'json':
            import json
            with open(filename, 'w') as f:
                json.dump(metrics.to_dict(), f, indent=2)
        
        elif format.lower() == 'csv':
            df = pd.DataFrame([metrics.to_dict()])
            df.to_csv(filename, index=False)
        
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def compare_experiments(self, other_calculator: 'MetricsCalculator') -> Dict[str, Any]:
        """Compare metrics with another experiment."""
        metrics1 = self.calculate_comprehensive_metrics()
        metrics2 = other_calculator.calculate_comprehensive_metrics()
        
        comparison = {}
        
        for field in metrics1.__dataclass_fields__:
            value1 = getattr(metrics1, field)
            value2 = getattr(metrics2, field)
            
            if isinstance(value1, (int, float)) and isinstance(value2, (int, float)):
                comparison[field] = {
                    'experiment1': value1,
                    'experiment2': value2,
                    'difference': value1 - value2,
                    'percent_change': ((value1 - value2) / value2 * 100) if value2 != 0 else 0
                }
        
        return comparison

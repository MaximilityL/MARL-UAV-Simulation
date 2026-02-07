"""
Benchmark suite for standardized UAV simulation testing.
"""

import numpy as np
import time
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass
import json
from pathlib import Path

from ..core.simulation import Simulation, SimulationConfig
from ..core.registry import registry
from .evaluator import Evaluator


@dataclass
class BenchmarkTask:
    """Definition of a benchmark task."""
    name: str
    description: str
    environment_config: Dict[str, Any]
    agent_config: Dict[str, Any]
    evaluation_episodes: int = 100
    success_criteria: Dict[str, float] = None
    difficulty_level: str = "medium"  # "easy", "medium", "hard", "expert"


class BenchmarkSuite:
    """Comprehensive benchmark suite for UAV simulation."""
    
    def __init__(self, output_dir: str = "benchmark_results"):
        """
        Initialize benchmark suite.
        
        Args:
            output_dir: Directory to save benchmark results
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.tasks: List[BenchmarkTask] = []
        self.evaluator = Evaluator(str(self.output_dir / "evaluations"))
        
        # Initialize standard benchmark tasks
        self._initialize_standard_tasks()
    
    def _initialize_standard_tasks(self):
        """Initialize standard benchmark tasks."""
        
        # Easy tasks
        self.add_task(BenchmarkTask(
            name="single_waypoint",
            description="Navigate to a single waypoint",
            environment_config={
                "type": "waypoint",
                "num_agents": 1,
                "num_waypoints": 1,
                "waypoint_radius": 1.0,
                "collision_distance": 0.5,
                "max_episode_steps": 500
            },
            agent_config={
                "type": "mappo",
                "hidden_dim": 128,
                "lr_actor": 1e-3
            },
            evaluation_episodes=50,
            success_criteria={"success_rate": 0.8},
            difficulty_level="easy"
        ))
        
        self.add_task(BenchmarkTask(
            name="multi_waypoint_basic",
            description="Navigate through multiple waypoints",
            environment_config={
                "type": "waypoint",
                "num_agents": 1,
                "num_waypoints": 3,
                "waypoint_radius": 0.8,
                "collision_distance": 0.4,
                "max_episode_steps": 1000
            },
            agent_config={
                "type": "mappo",
                "hidden_dim": 256,
                "lr_actor": 3e-4
            },
            evaluation_episodes=100,
            success_criteria={"success_rate": 0.7},
            difficulty_level="easy"
        ))
        
        # Medium tasks
        self.add_task(BenchmarkTask(
            name="two_agent_coordination",
            description="Two agents coordinate to visit waypoints",
            environment_config={
                "type": "waypoint",
                "num_agents": 2,
                "num_waypoints": 4,
                "waypoint_radius": 0.6,
                "collision_distance": 0.3,
                "max_episode_steps": 1500
            },
            agent_config={
                "type": "mappo",
                "hidden_dim": 256,
                "lr_actor": 3e-4
            },
            evaluation_episodes=100,
            success_criteria={"success_rate": 0.6},
            difficulty_level="medium"
        ))
        
        self.add_task(BenchmarkTask(
            name="dense_waypoint_navigation",
            description="Navigate through dense waypoint field",
            environment_config={
                "type": "waypoint",
                "num_agents": 1,
                "num_waypoints": 8,
                "waypoint_radius": 0.4,
                "collision_distance": 0.2,
                "max_episode_steps": 2000
            },
            agent_config={
                "type": "mappo",
                "hidden_dim": 512,
                "lr_actor": 1e-4
            },
            evaluation_episodes=100,
            success_criteria={"success_rate": 0.5},
            difficulty_level="medium"
        ))
        
        # Hard tasks
        self.add_task(BenchmarkTask(
            name="multi_agent_complex",
            description="Multiple agents with complex coordination",
            environment_config={
                "type": "waypoint",
                "num_agents": 4,
                "num_waypoints": 6,
                "waypoint_radius": 0.3,
                "collision_distance": 0.2,
                "max_episode_steps": 2500
            },
            agent_config={
                "type": "mappo",
                "hidden_dim": 512,
                "lr_actor": 1e-4
            },
            evaluation_episodes=150,
            success_criteria={"success_rate": 0.4},
            difficulty_level="hard"
        ))
        
        self.add_task(BenchmarkTask(
            name="safe_navigation",
            description="Navigation with safety constraints",
            environment_config={
                "type": "safe",
                "num_agents": 3,
                "num_waypoints": 5,
                "waypoint_radius": 0.4,
                "collision_distance": 0.25,
                "max_episode_steps": 2000,
                "use_safety_filter": True,
                "safety_margin": 0.1
            },
            agent_config={
                "type": "mappo",
                "hidden_dim": 256,
                "lr_actor": 3e-4
            },
            evaluation_episodes=100,
            success_criteria={"success_rate": 0.6, "collision_rate": 0.1},
            difficulty_level="hard"
        ))
        
        # Expert tasks
        self.add_task(BenchmarkTask(
            name="swarm_coordination",
            description="Large swarm coordination challenge",
            environment_config={
                "type": "waypoint",
                "num_agents": 8,
                "num_waypoints": 10,
                "waypoint_radius": 0.25,
                "collision_distance": 0.15,
                "max_episode_steps": 3000
            },
            agent_config={
                "type": "mappo",
                "hidden_dim": 1024,
                "lr_actor": 5e-5
            },
            evaluation_episodes=200,
            success_criteria={"success_rate": 0.3},
            difficulty_level="expert"
        ))
        
        self.add_task(BenchmarkTask(
            name="dynamic_obstacles",
            description="Navigation with dynamic obstacles",
            environment_config={
                "type": "waypoint",
                "num_agents": 2,
                "num_waypoints": 5,
                "waypoint_radius": 0.3,
                "collision_distance": 0.2,
                "max_episode_steps": 2000,
                "dynamic_obstacles": True,
                "obstacle_density": 0.3
            },
            agent_config={
                "type": "mappo",
                "hidden_dim": 512,
                "lr_actor": 1e-4
            },
            evaluation_episodes=150,
            success_criteria={"success_rate": 0.4},
            difficulty_level="expert"
        ))
    
    def add_task(self, task: BenchmarkTask) -> None:
        """Add a benchmark task."""
        self.tasks.append(task)
    
    def remove_task(self, task_name: str) -> bool:
        """Remove a benchmark task by name."""
        for i, task in enumerate(self.tasks):
            if task.name == task_name:
                del self.tasks[i]
                return True
        return False
    
    def get_task(self, task_name: str) -> Optional[BenchmarkTask]:
        """Get a benchmark task by name."""
        for task in self.tasks:
            if task.name == task_name:
                return task
        return None
    
    def list_tasks(self) -> List[str]:
        """List all benchmark task names."""
        return [task.name for task in self.tasks]
    
    def run_task(self, task_name: str, model_path: str) -> Dict[str, Any]:
        """Run a single benchmark task."""
        task = self.get_task(task_name)
        if task is None:
            raise ValueError(f"Task '{task_name}' not found")
        
        print(f"Running benchmark task: {task_name}")
        print(f"Description: {task.description}")
        print(f"Difficulty: {task.difficulty_level}")
        
        # Create simulation config
        sim_config = SimulationConfig(
            environment=task.environment_config.get('type', 'waypoint'),
            agent=task.agent_config.get('type', 'mappo'),
            num_episodes=task.evaluation_episodes,
            max_steps=task.environment_config.get('max_episode_steps', 1000),
            render=False
        )
        
        # Run evaluation
        start_time = time.time()
        metrics = self.evaluator.evaluate_model(
            model_path,
            sim_config,
            task.evaluation_episodes
        )
        evaluation_time = time.time() - start_time
        
        # Check success criteria
        success = self._check_success_criteria(metrics, task.success_criteria)
        
        result = {
            'task_name': task.name,
            'task_description': task.description,
            'difficulty_level': task.difficulty_level,
            'model_path': model_path,
            'evaluation_time': evaluation_time,
            'metrics': metrics.to_dict(),
            'success_criteria_met': success,
            'passed_benchmark': success
        }
        
        # Save individual task result
        self._save_task_result(result)
        
        print(f"Task completed in {evaluation_time:.2f}s")
        print(f"Success rate: {metrics.success_rate:.3f}")
        print(f"Average reward: {metrics.avg_reward:.3f}")
        print(f"Passed: {success}")
        
        return result
    
    def run_all_tasks(self, model_path: str, difficulty_filter: Optional[str] = None) -> Dict[str, Any]:
        """Run all benchmark tasks (or filtered by difficulty)."""
        tasks_to_run = self.tasks
        
        if difficulty_filter:
            tasks_to_run = [t for t in self.tasks if t.difficulty_level == difficulty_filter]
        
        if not tasks_to_run:
            print("No tasks to run")
            return {}
        
        print(f"Running {len(tasks_to_run)} benchmark tasks")
        
        results = {}
        passed_tasks = 0
        total_time = 0
        
        for task in tasks_to_run:
            try:
                result = self.run_task(task.name, model_path)
                results[task.name] = result
                
                if result['passed_benchmark']:
                    passed_tasks += 1
                
                total_time += result['evaluation_time']
                
            except Exception as e:
                print(f"Error running task {task.name}: {e}")
                results[task.name] = {
                    'task_name': task.name,
                    'error': str(e),
                    'passed_benchmark': False
                }
        
        # Generate summary
        summary = {
            'total_tasks': len(tasks_to_run),
            'passed_tasks': passed_tasks,
            'failed_tasks': len(tasks_to_run) - passed_tasks,
            'pass_rate': passed_tasks / len(tasks_to_run),
            'total_time': total_time,
            'model_path': model_path,
            'results': results
        }
        
        # Save summary
        self._save_benchmark_summary(summary)
        
        print(f"\nBenchmark Summary:")
        print(f"Passed: {passed_tasks}/{len(tasks_to_run)} ({passed_tasks/len(tasks_to_run)*100:.1f}%)")
        print(f"Total time: {total_time:.2f}s")
        
        return summary
    
    def compare_models(self, model_paths: List[str], task_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Compare multiple models on benchmark tasks."""
        tasks_to_run = task_names if task_names else [t.name for t in self.tasks]
        
        comparison_results = {}
        
        for model_path in model_paths:
            model_name = Path(model_path).stem
            print(f"\nEvaluating model: {model_name}")
            
            model_results = {}
            for task_name in tasks_to_run:
                try:
                    result = self.run_task(task_name, model_path)
                    model_results[task_name] = result
                except Exception as e:
                    print(f"Error running task {task_name}: {e}")
                    model_results[task_name] = {'error': str(e)}
            
            comparison_results[model_name] = model_results
        
        # Generate comparison report
        comparison_report = self._generate_comparison_report(comparison_results)
        comparison_results['comparison_report'] = comparison_report
        
        # Save comparison results
        self._save_comparison_results(comparison_results)
        
        return comparison_results
    
    def _check_success_criteria(self, metrics, criteria: Optional[Dict[str, float]]) -> bool:
        """Check if metrics meet success criteria."""
        if not criteria:
            return True
        
        for metric_name, threshold in criteria.items():
            if not hasattr(metrics, metric_name):
                continue
            
            metric_value = getattr(metrics, metric_name)
            
            # For metrics like collision_rate, lower is better
            if metric_name in ['collision_rate', 'failure_rate']:
                if metric_value > threshold:
                    return False
            else:
                # For most metrics, higher is better
                if metric_value < threshold:
                    return False
        
        return True
    
    def _generate_comparison_report(self, comparison_results: Dict[str, Any]) -> str:
        """Generate comparison report for multiple models."""
        report = "Model Comparison Report\n" + "=" * 50 + "\n\n"
        
        # Calculate overall scores
        model_scores = {}
        for model_name, model_results in comparison_results.items():
            if model_name == 'comparison_report':
                continue
            
            passed_tasks = sum(1 for result in model_results.values() 
                             if result.get('passed_benchmark', False))
            total_tasks = len([r for r in model_results.values() if 'error' not in r])
            
            if total_tasks > 0:
                model_scores[model_name] = passed_tasks / total_tasks
            else:
                model_scores[model_name] = 0.0
        
        # Sort models by score
        sorted_models = sorted(model_scores.items(), key=lambda x: x[1], reverse=True)
        
        for rank, (model_name, score) in enumerate(sorted_models):
            report += f"{rank+1}. {model_name}\n"
            report += f"   Overall Score: {score:.3f} ({score*100:.1f}%)\n"
            
            # Task breakdown
            model_results = comparison_results[model_name]
            passed_tasks = [task for task, result in model_results.items() 
                          if result.get('passed_benchmark', False)]
            failed_tasks = [task for task, result in model_results.items() 
                          if not result.get('passed_benchmark', False) and 'error' not in result]
            
            if passed_tasks:
                report += f"   Passed: {', '.join(passed_tasks)}\n"
            if failed_tasks:
                report += f"   Failed: {', '.join(failed_tasks)}\n"
            
            report += "\n"
        
        return report
    
    def _save_task_result(self, result: Dict[str, Any]) -> None:
        """Save individual task result."""
        filename = self.output_dir / f"task_{result['task_name']}.json"
        with open(filename, 'w') as f:
            json.dump(result, f, indent=2, default=str)
    
    def _save_benchmark_summary(self, summary: Dict[str, Any]) -> None:
        """Save benchmark summary."""
        filename = self.output_dir / "benchmark_summary.json"
        with open(filename, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
    
    def _save_comparison_results(self, results: Dict[str, Any]) -> None:
        """Save comparison results."""
        filename = self.output_dir / "model_comparison.json"
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    
    def generate_leaderboard(self) -> Dict[str, Any]:
        """Generate leaderboard from all benchmark results."""
        leaderboard = {}
        
        # Load all task results
        task_files = list(self.output_dir.glob("task_*.json"))
        
        for task_file in task_files:
            with open(task_file, 'r') as f:
                result = json.load(f)
                
            task_name = result['task_name']
            model_name = Path(result['model_path']).stem
            
            if task_name not in leaderboard:
                leaderboard[task_name] = {}
            
            leaderboard[task_name][model_name] = {
                'success_rate': result['metrics']['success_rate'],
                'avg_reward': result['metrics']['avg_reward'],
                'passed': result['passed_benchmark'],
                'evaluation_time': result['evaluation_time']
            }
        
        # Sort each task by success rate
        for task_name in leaderboard:
            sorted_models = sorted(
                leaderboard[task_name].items(),
                key=lambda x: x[1]['success_rate'],
                reverse=True
            )
            leaderboard[task_name] = dict(sorted_models)
        
        # Save leaderboard
        filename = self.output_dir / "leaderboard.json"
        with open(filename, 'w') as f:
            json.dump(leaderboard, f, indent=2)
        
        return leaderboard

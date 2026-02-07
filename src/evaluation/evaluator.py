"""
Main evaluator for UAV simulation experiments.
"""

import numpy as np
import time
import logging
from typing import Dict, List, Any, Optional, Callable
from pathlib import Path

from ..core.simulation import Simulation, SimulationConfig
from ..core.registry import registry
from .metrics import MetricsCalculator, PerformanceMetrics
from ..utils.data_utils import ExperimentLogger


class Evaluator:
    """Comprehensive evaluator for UAV simulation experiments."""
    
    def __init__(
        self,
        output_dir: str = "evaluation_results",
        save_trajectories: bool = True,
        save_detailed_logs: bool = True
    ):
        """
        Initialize evaluator.
        
        Args:
            output_dir: Directory to save evaluation results
            save_trajectories: Whether to save trajectory data
            save_detailed_logs: Whether to save detailed logs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.save_trajectories = save_trajectories
        self.save_detailed_logs = save_detailed_logs
        
        self.logger = logging.getLogger(__name__)
        self.metrics_calculator = MetricsCalculator()
        
        # Results storage
        self.evaluation_results: List[Dict[str, Any]] = []
        self.trajectories: List[List[np.ndarray]] = []
        
    def evaluate_model(
        self,
        model_path: str,
        config: SimulationConfig,
        num_episodes: int = 100,
        render: bool = False,
        detailed_metrics: bool = True
    ) -> PerformanceMetrics:
        """
        Evaluate a trained model.
        
        Args:
            model_path: Path to trained model
            config: Simulation configuration
            num_episodes: Number of evaluation episodes
            render: Whether to render episodes
            detailed_metrics: Whether to compute detailed metrics
            
        Returns:
            Performance metrics
        """
        self.logger.info(f"Evaluating model: {model_path}")
        
        # Setup simulation
        simulation = Simulation(config)
        simulation.setup()
        
        # Load model
        if hasattr(simulation.agent, 'load'):
            simulation.agent.load(model_path)
            simulation.agent.eval()
        
        # Evaluation loop
        episode_results = []
        episode_trajectories = []
        
        start_time = time.time()
        
        for episode in range(num_episodes):
            self.logger.info(f"Running evaluation episode {episode + 1}/{num_episodes}")
            
            # Run episode
            episode_info = simulation.run_episode(episode)
            
            # Extract trajectory data
            if hasattr(simulation.env, 'trajectory_history'):
                trajectories = [np.array(traj) for traj in simulation.env.trajectory_history]
                episode_trajectories.append(trajectories)
            
            # Store episode data
            episode_data = {
                'episode': episode,
                'reward': episode_info['reward'],
                'length': episode_info['length'],
                'success': episode_info['success'],
                'info': episode_info,
                'trajectories': trajectories if self.save_trajectories else None
            }
            
            episode_results.append(episode_data)
            
            # Add to metrics calculator
            self.metrics_calculator.add_episode_data(episode_data)
            
            # Render if requested
            if render and episode < 5:  # Only render first 5 episodes
                simulation.render()
        
        evaluation_time = time.time() - start_time
        
        # Calculate metrics
        metrics = self.metrics_calculator.calculate_comprehensive_metrics()
        
        # Store results
        result = {
            'model_path': model_path,
            'config': config,
            'num_episodes': num_episodes,
            'evaluation_time': evaluation_time,
            'metrics': metrics.to_dict(),
            'episode_results': episode_results,
            'trajectories': episode_trajectories if self.save_trajectories else None
        }
        
        self.evaluation_results.append(result)
        
        # Save results
        self._save_evaluation_result(result)
        
        simulation.close()
        
        self.logger.info(f"Evaluation completed in {evaluation_time:.2f}s")
        self.logger.info(f"Success rate: {metrics.success_rate:.3f}")
        self.logger.info(f"Average reward: {metrics.avg_reward:.3f}")
        
        return metrics
    
    def compare_models(
        self,
        model_paths: List[str],
        config: SimulationConfig,
        num_episodes: int = 100,
        statistical_test: bool = True
    ) -> Dict[str, Any]:
        """
        Compare multiple models.
        
        Args:
            model_paths: List of model paths to compare
            config: Simulation configuration
            num_episodes: Number of evaluation episodes per model
            statistical_test: Whether to perform statistical tests
            
        Returns:
            Comparison results
        """
        self.logger.info(f"Comparing {len(model_paths)} models")
        
        comparison_results = {}
        all_metrics = []
        
        # Evaluate each model
        for i, model_path in enumerate(model_paths):
            self.logger.info(f"Evaluating model {i+1}/{len(model_paths)}: {model_path}")
            
            metrics = self.evaluate_model(model_path, config, num_episodes)
            all_metrics.append(metrics)
            
            comparison_results[model_path] = metrics.to_dict()
        
        # Perform statistical comparison
        if statistical_test and len(all_metrics) >= 2:
            comparison_results['statistical_tests'] = self._perform_statistical_tests(
                model_paths, all_metrics
            )
        
        # Generate comparison report
        comparison_results['comparison_report'] = self._generate_comparison_report(
            model_paths, all_metrics
        )
        
        # Save comparison results
        self._save_comparison_results(comparison_results)
        
        return comparison_results
    
    def evaluate_curriculum(
        self,
        curriculum_stages: List[Dict[str, Any]],
        base_config: SimulationConfig,
        episodes_per_stage: int = 100
    ) -> Dict[str, Any]:
        """
        Evaluate curriculum learning performance.
        
        Args:
            curriculum_stages: List of curriculum stage configurations
            base_config: Base simulation configuration
            episodes_per_stage: Number of episodes per stage
            
        Returns:
            Curriculum evaluation results
        """
        self.logger.info(f"Evaluating curriculum with {len(curriculum_stages)} stages")
        
        curriculum_results = {}
        
        for i, stage_config in enumerate(curriculum_stages):
            self.logger.info(f"Evaluating stage {i+1}: {stage_config.get('name', f'Stage {i+1}')}")
            
            # Merge stage config with base config
            stage_sim_config = self._merge_configs(base_config, stage_config)
            
            # Evaluate stage
            metrics = self.evaluate_model(
                f"stage_{i}",  # Use stage identifier as model path
                stage_sim_config,
                episodes_per_stage
            )
            
            curriculum_results[f'stage_{i}'] = {
                'name': stage_config.get('name', f'Stage {i+1}'),
                'config': stage_config,
                'metrics': metrics.to_dict()
            }
        
        # Analyze curriculum progression
        curriculum_results['progression_analysis'] = self._analyze_curriculum_progression(
            curriculum_results
        )
        
        # Save curriculum results
        self._save_curriculum_results(curriculum_results)
        
        return curriculum_results
    
    def benchmark_environment(
        self,
        environment_configs: List[Dict[str, Any]],
        agent_config: Dict[str, Any],
        num_episodes: int = 50
    ) -> Dict[str, Any]:
        """
        Benchmark different environment configurations.
        
        Args:
            environment_configs: List of environment configurations
            agent_config: Agent configuration
            num_episodes: Number of episodes per configuration
            
        Returns:
            Benchmark results
        """
        self.logger.info(f"Benchmarking {len(environment_configs)} environment configurations")
        
        benchmark_results = {}
        
        for i, env_config in enumerate(environment_configs):
            config_name = env_config.get('name', f'Config_{i}')
            self.logger.info(f"Benchmarking configuration {i+1}: {config_name}")
            
            # Create simulation config
            sim_config = SimulationConfig(
                environment=env_config.get('type', 'waypoint'),
                agent='mappo',  # Default agent
                num_episodes=num_episodes,
                render=False
            )
            
            # Evaluate configuration
            metrics = self.evaluate_model(
                f"benchmark_{i}",  # Use benchmark identifier
                sim_config,
                num_episodes
            )
            
            benchmark_results[config_name] = {
                'config': env_config,
                'metrics': metrics.to_dict()
            }
        
        # Generate benchmark report
        benchmark_results['benchmark_report'] = self._generate_benchmark_report(benchmark_results)
        
        # Save benchmark results
        self._save_benchmark_results(benchmark_results)
        
        return benchmark_results
    
    def _perform_statistical_tests(self, model_paths: List[str], metrics_list: List[PerformanceMetrics]) -> Dict[str, Any]:
        """Perform statistical tests between models."""
        try:
            from scipy import stats
            
            statistical_results = {}
            
            # Compare success rates
            success_rates = [m.success_rate for m in metrics_list]
            if len(success_rates) >= 2:
                # Paired t-test between first two models
                t_stat, p_value = stats.ttest_ind(success_rates[0], success_rates[1])
                statistical_results['success_rate_test'] = {
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'significant': p_value < 0.05
                }
            
            # Compare average rewards
            avg_rewards = [m.avg_reward for m in metrics_list]
            if len(avg_rewards) >= 2:
                t_stat, p_value = stats.ttest_ind(avg_rewards[0], avg_rewards[1])
                statistical_results['avg_reward_test'] = {
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'significant': p_value < 0.05
                }
            
            return statistical_results
            
        except ImportError:
            self.logger.warning("SciPy not available for statistical tests")
            return {}
    
    def _generate_comparison_report(self, model_paths: List[str], metrics_list: List[PerformanceMetrics]) -> str:
        """Generate comparison report."""
        report = "Model Comparison Report\n" + "=" * 50 + "\n\n"
        
        # Sort models by success rate
        sorted_indices = sorted(range(len(metrics_list)), key=lambda i: metrics_list[i].success_rate, reverse=True)
        
        for rank, idx in enumerate(sorted_indices):
            model_name = Path(model_paths[idx]).stem
            metrics = metrics_list[idx]
            
            report += f"{rank+1}. {model_name}\n"
            report += f"   Success Rate: {metrics.success_rate:.3f} ({metrics.success_rate*100:.1f}%)\n"
            report += f"   Average Reward: {metrics.avg_reward:.3f} ± {metrics.std_reward:.3f}\n"
            report += f"   Collision Rate: {metrics.collision_rate:.3f}\n"
            report += f"   Path Efficiency: {metrics.path_efficiency:.3f}\n\n"
        
        return report
    
    def _analyze_curriculum_progression(self, curriculum_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze curriculum learning progression."""
        stages = [k for k in curriculum_results.keys() if k.startswith('stage_')]
        
        progression_metrics = {
            'success_rates': [],
            'avg_rewards': [],
            'collision_rates': [],
            'improvement_rates': []
        }
        
        for stage_key in stages:
            metrics = curriculum_results[stage_key]['metrics']
            progression_metrics['success_rates'].append(metrics['success_rate'])
            progression_metrics['avg_rewards'].append(metrics['avg_reward'])
            progression_metrics['collision_rates'].append(metrics['collision_rate'])
        
        # Calculate improvement rates
        for i in range(1, len(progression_metrics['success_rates'])):
            prev_success = progression_metrics['success_rates'][i-1]
            curr_success = progression_metrics['success_rates'][i]
            improvement = (curr_success - prev_success) / prev_success if prev_success > 0 else 0
            progression_metrics['improvement_rates'].append(improvement)
        
        return progression_metrics
    
    def _generate_benchmark_report(self, benchmark_results: Dict[str, Any]) -> str:
        """Generate benchmark report."""
        report = "Environment Benchmark Report\n" + "=" * 50 + "\n\n"
        
        # Sort by success rate
        sorted_configs = sorted(
            benchmark_results.items(),
            key=lambda x: x[1]['metrics']['success_rate'],
            reverse=True
        )
        
        for rank, (config_name, result) in enumerate(sorted_configs):
            if config_name == 'benchmark_report':
                continue
                
            metrics = result['metrics']
            
            report += f"{rank+1}. {config_name}\n"
            report += f"   Success Rate: {metrics['success_rate']:.3f}\n"
            report += f"   Average Reward: {metrics['avg_reward']:.3f}\n"
            report += f"   Average Episode Length: {metrics['avg_episode_length']:.1f}\n\n"
        
        return report
    
    def _merge_configs(self, base_config: SimulationConfig, override_config: Dict[str, Any]) -> SimulationConfig:
        """Merge configuration dictionaries."""
        # This is a simplified merge - in practice, you'd want more sophisticated merging
        merged_config = SimulationConfig(
            environment=override_config.get('environment', base_config.environment),
            agent=override_config.get('agent', base_config.agent),
            num_episodes=override_config.get('num_episodes', base_config.num_episodes),
            max_steps=override_config.get('max_steps', base_config.max_steps),
            render=override_config.get('render', base_config.render)
        )
        
        return merged_config
    
    def _save_evaluation_result(self, result: Dict[str, Any]) -> None:
        """Save individual evaluation result."""
        import json
        
        model_name = Path(result['model_path']).stem
        filename = self.output_dir / f"evaluation_{model_name}.json"
        
        # Convert non-serializable objects
        serializable_result = result.copy()
        serializable_result['metrics'] = result['metrics']
        
        with open(filename, 'w') as f:
            json.dump(serializable_result, f, indent=2, default=str)
    
    def _save_comparison_results(self, results: Dict[str, Any]) -> None:
        """Save comparison results."""
        import json
        
        filename = self.output_dir / "model_comparison.json"
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    
    def _save_curriculum_results(self, results: Dict[str, Any]) -> None:
        """Save curriculum evaluation results."""
        import json
        
        filename = self.output_dir / "curriculum_evaluation.json"
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    
    def _save_benchmark_results(self, results: Dict[str, Any]) -> None:
        """Save benchmark results."""
        import json
        
        filename = self.output_dir / "environment_benchmark.json"
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    
    def generate_summary_report(self) -> str:
        """Generate summary report of all evaluations."""
        if not self.evaluation_results:
            return "No evaluation results available."
        
        report = "Evaluation Summary Report\n" + "=" * 50 + "\n\n"
        report += f"Total Evaluations: {len(self.evaluation_results)}\n\n"
        
        # Aggregate statistics
        all_success_rates = [r['metrics']['success_rate'] for r in self.evaluation_results]
        all_avg_rewards = [r['metrics']['avg_reward'] for r in self.evaluation_results]
        
        report += "Aggregate Statistics:\n"
        report += f"  Average Success Rate: {np.mean(all_success_rates):.3f} ± {np.std(all_success_rates):.3f}\n"
        report += f"  Average Reward: {np.mean(all_avg_rewards):.3f} ± {np.std(all_avg_rewards):.3f}\n"
        report += f"  Best Success Rate: {np.max(all_success_rates):.3f}\n"
        report += f"  Best Average Reward: {np.max(all_avg_rewards):.3f}\n\n"
        
        # Individual results
        report += "Individual Results:\n"
        for i, result in enumerate(self.evaluation_results):
            model_name = Path(result['model_path']).stem
            metrics = result['metrics']
            
            report += f"  {i+1}. {model_name}\n"
            report += f"     Success Rate: {metrics['success_rate']:.3f}\n"
            report += f"     Average Reward: {metrics['avg_reward']:.3f}\n"
            report += f"     Evaluation Time: {result['evaluation_time']:.2f}s\n"
        
        return report

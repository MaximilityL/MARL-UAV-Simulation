"""
Experiment management for systematic testing and evaluation.
"""

from typing import Dict, List, Any, Optional, Union
import json
import os
import time
import logging
from dataclasses import dataclass, asdict
from datetime import datetime

from .simulation import Simulation, SimulationConfig
from .registry import registry


@dataclass
class ExperimentConfig:
    """Configuration for experiments."""
    name: str
    description: str
    simulations: List[SimulationConfig]
    output_dir: str = "experiments"
    tags: List[str] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = []
        if self.metadata is None:
            self.metadata = {}


class Experiment:
    """Manages systematic experiments with multiple simulations."""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.experiment_dir = os.path.join(config.output_dir, config.name)
        self.results: List[Dict[str, Any]] = []
        self.logger = logging.getLogger(__name__)
        
        # Create experiment directory
        os.makedirs(self.experiment_dir, exist_ok=True)
        
        # Save experiment config
        config_path = os.path.join(self.experiment_dir, "config.json")
        with open(config_path, 'w') as f:
            json.dump(asdict(config), f, indent=2)
    
    def run(self) -> Dict[str, Any]:
        """Run all simulations in the experiment."""
        self.logger.info(f"Starting experiment: {self.config.name}")
        
        start_time = time.time()
        experiment_results = {
            "experiment_name": self.config.name,
            "description": self.config.description,
            "start_time": datetime.now().isoformat(),
            "simulations": [],
            "summary": {}
        }
        
        for i, sim_config in enumerate(self.config.simulations):
            self.logger.info(f"Running simulation {i+1}/{len(self.config.simulations)}")
            
            # Create and run simulation
            simulation = Simulation(sim_config)
            sim_results = simulation.run()
            
            # Store results
            sim_result = {
                "simulation_id": i,
                "config": asdict(sim_config),
                "results": sim_results,
                "timestamp": datetime.now().isoformat()
            }
            
            experiment_results["simulations"].append(sim_result)
            self.results.append(sim_result)
            
            # Save individual simulation results
            sim_results_path = os.path.join(self.experiment_dir, f"simulation_{i}.json")
            with open(sim_results_path, 'w') as f:
                json.dump(sim_result, f, indent=2)
            
            simulation.close()
        
        # Calculate experiment summary
        experiment_results["end_time"] = datetime.now().isoformat()
        experiment_results["total_time"] = time.time() - start_time
        
        # Aggregate statistics
        all_rewards = [sim["results"]["avg_reward"] for sim in experiment_results["simulations"]]
        all_success_rates = [sim["results"]["success_rate"] for sim in experiment_results["simulations"]]
        
        experiment_results["summary"] = {
            "total_simulations": len(self.config.simulations),
            "best_avg_reward": max(all_rewards),
            "worst_avg_reward": min(all_rewards),
            "mean_avg_reward": sum(all_rewards) / len(all_rewards),
            "best_success_rate": max(all_success_rates),
            "mean_success_rate": sum(all_success_rates) / len(all_success_rates)
        }
        
        # Save complete experiment results
        results_path = os.path.join(self.experiment_dir, "experiment_results.json")
        with open(results_path, 'w') as f:
            json.dump(experiment_results, f, indent=2)
        
        self.logger.info(f"Experiment complete: {self.config.name}")
        self.logger.info(f"Results saved to: {self.experiment_dir}")
        
        return experiment_results
    
    def compare_results(self) -> Dict[str, Any]:
        """Compare results across all simulations."""
        if not self.results:
            return {}
        
        comparison = {
            "simulation_count": len(self.results),
            "metrics": {
                "avg_rewards": [sim["results"]["avg_reward"] for sim in self.results],
                "success_rates": [sim["results"]["success_rate"] for sim in self.results],
                "avg_lengths": [sim["results"]["avg_length"] for sim in self.results]
            },
            "rankings": {
                "by_reward": sorted(
                    enumerate(self.results), 
                    key=lambda x: x[1]["results"]["avg_reward"], 
                    reverse=True
                ),
                "by_success_rate": sorted(
                    enumerate(self.results), 
                    key=lambda x: x[1]["results"]["success_rate"], 
                    reverse=True
                )
            }
        }
        
        return comparison
    
    def generate_report(self) -> str:
        """Generate a text report of the experiment."""
        if not self.results:
            return "No results to report."
        
        comparison = self.compare_results()
        
        report = f"""
Experiment Report: {self.config.name}
{'=' * 50}

Description: {self.config.description}
Total Simulations: {comparison['simulation_count']}

Performance Summary:
- Best Average Reward: {max(comparison['metrics']['avg_rewards']):.3f}
- Worst Average Reward: {min(comparison['metrics']['avg_rewards']):.3f}
- Mean Average Reward: {sum(comparison['metrics']['avg_rewards'])/len(comparison['metrics']['avg_rewards']):.3f}

- Best Success Rate: {max(comparison['metrics']['success_rates']):.3f}
- Mean Success Rate: {sum(comparison['metrics']['success_rates'])/len(comparison['metrics']['success_rates']):.3f}

Top 3 Simulations by Reward:
"""
        
        for i, (sim_id, sim_result) in enumerate(comparison['rankings']['by_reward'][:3]):
            report += f"{i+1}. Simulation {sim_id}: {sim_result['results']['avg_reward']:.3f}\n"
        
        return report

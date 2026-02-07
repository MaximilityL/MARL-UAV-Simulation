#!/usr/bin/env python3
"""
Evaluation script for UAV simulation framework.

Usage:
    python scripts/evaluate.py --model models/best_model.pth --config configs/default.yaml
    python scripts/evaluate.py --model model1.pth --compare model2.pth model3.pth
"""

import argparse
import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.utils.config import load_config, validate_config
from src.utils.logging import setup_logging
from src.core.registry import registry
from src.evaluation.evaluator import Evaluator
from src.evaluation.benchmarks import BenchmarkSuite


def register_components():
    """Register all framework components."""
    # Register environments
    from src.environments import WaypointEnvironment, SafeEnvironment
    registry.register_environment("waypoint", WaypointEnvironment)
    registry.register_environment("safe", SafeEnvironment)
    
    # Register agents
    from src.agents import MAPPOAgent, RandomAgent, HeuristicAgent
    registry.register_agent("mappo", MAPPOAgent)
    registry.register_agent("random", RandomAgent)
    registry.register_agent("heuristic", HeuristicAgent)


def create_simulation_config(config):
    """Create simulation configuration from config object."""
    from src.core.simulation import SimulationConfig
    
    return SimulationConfig(
        environment=config.environment.type,
        agent=config.agent.type,
        num_episodes=config.evaluation.num_episodes,
        max_steps=config.environment.max_episode_steps,
        render=config.evaluation.render,
        device=config.agent.device
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate UAV simulation agents")
    parser.add_argument("--model", type=str, help="Model path to evaluate")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Configuration file")
    parser.add_argument("--compare", nargs="+", help="Multiple models to compare")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark suite")
    parser.add_argument("--output", type=str, default="evaluation_results", help="Output directory")
    parser.add_argument("--episodes", type=int, help="Number of evaluation episodes")
    parser.add_argument("--render", action="store_true", help="Render evaluation")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.debug else "INFO"
    setup_logging(level=log_level, log_dir="logs")
    logger = __import__("logging").getLogger(__name__)
    
    try:
        # Load configuration
        config = load_config(args.config)
        validate_config(config)
        
        # Override config with command line arguments
        if args.episodes:
            config.evaluation.num_episodes = args.episodes
        if args.render:
            config.evaluation.render = True
        
        logger.info(f"Loaded configuration from {args.config}")
        
        # Register framework components
        register_components()
        
        # Create evaluator
        evaluator = Evaluator(
            output_dir=args.output,
            save_trajectories=config.evaluation.save_trajectories,
            save_detailed_logs=config.evaluation.compute_metrics
        )
        
        if args.benchmark:
            # Run benchmark suite
            logger.info("Running benchmark suite")
            benchmark_suite = BenchmarkSuite(args.output)
            
            if args.model:
                # Run all benchmarks for the model
                results = benchmark_suite.run_all_tasks(args.model)
                logger.info(f"Benchmark completed: {results['pass_rate']:.1%} pass rate")
            else:
                logger.error("Benchmark requires --model argument")
                return 1
        
        elif args.compare:
            # Compare multiple models
            logger.info(f"Comparing {len(args.compare)} models")
            sim_config = create_simulation_config(config)
            
            comparison_results = evaluator.compare_models(
                args.compare,
                sim_config,
                config.evaluation.num_episodes
            )
            
            logger.info("Model comparison completed")
            logger.info(comparison_results.get('comparison_report', 'No report available'))
        
        elif args.model:
            # Evaluate single model
            logger.info(f"Evaluating model: {args.model}")
            sim_config = create_simulation_config(config)
            
            metrics = evaluator.evaluate_model(
                args.model,
                sim_config,
                config.evaluation.num_episodes,
                render=config.evaluation.render
            )
            
            logger.info("Evaluation completed:")
            logger.info(f"  Success Rate: {metrics.success_rate:.3f} ({metrics.success_rate*100:.1f}%)")
            logger.info(f"  Average Reward: {metrics.avg_reward:.3f} ± {metrics.std_reward:.3f}")
            logger.info(f"  Collision Rate: {metrics.collision_rate:.3f}")
            logger.info(f"  Path Efficiency: {metrics.path_efficiency:.3f}")
            
            # Generate and save report
            report = evaluator.generate_summary_report()
            with open(Path(args.output) / "evaluation_report.txt", 'w') as f:
                f.write(report)
            
            logger.info(f"Evaluation report saved to {args.output}/evaluation_report.txt")
        
        else:
            logger.error("Either --model, --compare, or --benchmark must be specified")
            return 1
        
        logger.info("Evaluation completed successfully!")
        return 0
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise


if __name__ == "__main__":
    exit(main())

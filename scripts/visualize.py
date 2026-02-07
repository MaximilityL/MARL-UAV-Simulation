#!/usr/bin/env python3
"""
Visualization script for UAV simulation results.

Usage:
    python scripts/visualize.py --data evaluation_results/evaluation_model.json
    python scripts/visualize.py --trajectories trajectories/ --output plots/
"""

import argparse
import sys
import os
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.utils.data_utils import load_experiment_data
from src.visualization.plots import TrajectoryPlotter, MetricsPlotter
from src.visualization.live_viz import LiveVisualizer
from src.visualization.viz_3d import Visualizer3D


def load_trajectories(trajectory_dir: str) -> list:
    """Load trajectories from directory."""
    trajectory_dir = Path(trajectory_dir)
    trajectories = []
    
    # Look for trajectory files
    for agent_file in sorted(trajectory_dir.glob("agent_*_trajectory.npy")):
        trajectory = np.load(agent_file)
        trajectories.append(trajectory)
    
    return trajectories


def visualize_evaluation_results(data_path: str, output_dir: str = "plots"):
    """Visualize evaluation results."""
    data_path = Path(data_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    if data_path.is_file():
        # Single file
        data = load_experiment_data(str(data_path.parent))
    else:
        # Directory
        data = load_experiment_data(str(data_path))
    
    print(f"Loaded data from {data_path}")
    
    # Initialize plotters
    trajectory_plotter = TrajectoryPlotter()
    metrics_plotter = MetricsPlotter()
    
    # Plot trajectories if available
    if 'trajectories' in data and data['trajectories']:
        print("Plotting trajectories...")
        
        # 3D trajectories
        fig_3d = trajectory_plotter.plot_3d_trajectories(
            data['trajectories'],
            save_path=str(output_dir / "trajectories_3d.png")
        )
        
        # 2D trajectories (top view)
        fig_2d = trajectory_plotter.plot_2d_trajectories(
            data['trajectories'],
            plane="xy",
            save_path=str(output_dir / "trajectories_2d.png")
        )
        
        print(f"Trajectory plots saved to {output_dir}")
    
    # Plot metrics if available
    if 'episodes' in data:
        print("Plotting metrics...")
        
        # Extract metrics from episode data
        episodes_data = data['episodes']
        metrics_data = {}
        
        # Collect different metrics
        for episode in episodes_data:
            for key, value in episode.items():
                if isinstance(value, (int, float)) and key not in ['episode']:
                    if key not in metrics_data:
                        metrics_data[key] = []
                    metrics_data[key].append(value)
        
        if metrics_data:
            # Learning curves
            fig_learning = metrics_plotter.plot_learning_curves(
                metrics_data,
                save_path=str(output_dir / "learning_curves.png")
            )
            
            # Reward distribution
            if 'reward' in metrics_data:
                fig_reward = metrics_plotter.plot_reward_distribution(
                    metrics_data['reward'],
                    save_path=str(output_dir / "reward_distribution.png")
                )
            
            # Success rate over time
            if 'success' in metrics_data:
                episodes = [ep.get('episode', i) for i, ep in enumerate(episodes_data)]
                success_rates = [ep.get('success', False) for ep in episodes_data]
                
                # Calculate moving average
                window_size = min(50, len(success_rates))
                moving_avg = []
                for i in range(len(success_rates)):
                    start_idx = max(0, i - window_size + 1)
                    window = success_rates[start_idx:i+1]
                    moving_avg.append(sum(window) / len(window))
                
                fig_success = metrics_plotter.plot_success_rate(
                    episodes,
                    moving_avg,
                    save_path=str(output_dir / "success_rate.png")
                )
        
        print(f"Metrics plots saved to {output_dir}")
    
    # Create interactive 3D visualization if plotly available
    try:
        visualizer_3d = Visualizer3D(backend="plotly")
        
        if 'trajectories' in data and data['trajectories']:
            print("Creating interactive 3D visualization...")
            
            fig_interactive = visualizer_3d.create_interactive_plot(
                data['trajectories'],
                save_path=str(output_dir / "interactive_3d.html")
            )
            
            print(f"Interactive visualization saved to {output_dir}/interactive_3d.html")
    
    except ImportError:
        print("Plotly not available for interactive visualization")


def visualize_live_simulation(config_path: str):
    """Start live visualization for simulation."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    
    from src.utils.config import load_config
    from src.core.registry import registry
    from src.core.simulation import Simulation, SimulationConfig
    
    # Load configuration
    config = load_config(config_path)
    
    # Register components
    from src.environments import WaypointEnvironment
    from src.agents import MAPPOAgent
    registry.register_environment("waypoint", WaypointEnvironment)
    registry.register_agent("mappo", MAPPOAgent)
    
    # Create simulation
    sim_config = SimulationConfig(
        environment=config.environment.type,
        agent=config.agent.type,
        num_episodes=1,  # Just for visualization
        max_steps=config.environment.max_episode_steps,
        render=True
    )
    
    simulation = Simulation(sim_config)
    simulation.setup()
    
    # Create live visualizer
    visualizer = LiveVisualizer(
        num_agents=config.environment.num_agents,
        update_interval=100
    )
    
    # Start visualization
    visualizer.start()
    
    try:
        # Run one episode with live updates
        episode_info = simulation.run_episode(0)
        
        print("Live visualization completed")
        print(f"Episode reward: {episode_info['reward']}")
        print(f"Episode length: {episode_info['length']}")
        print(f"Success: {episode_info['success']}")
        
    except KeyboardInterrupt:
        print("Live visualization interrupted")
    
    finally:
        visualizer.stop()
        simulation.close()


def create_comparison_plots(model_results: dict, output_dir: str = "plots"):
    """Create comparison plots for multiple models."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_plotter = MetricsPlotter()
    
    # Prepare comparison data
    comparison_data = {}
    metrics_to_plot = ['success_rate', 'avg_reward', 'collision_rate', 'path_efficiency']
    
    for model_name, results in model_results.items():
        comparison_data[model_name] = {}
        
        if 'metrics' in results:
            for metric in metrics_to_plot:
                if metric in results['metrics']:
                    # Create a list with the single metric value for plotting
                    comparison_data[model_name][metric] = [results['metrics'][metric]]
    
    # Create comparison plot
    if comparison_data:
        fig_comparison = metrics_plotter.plot_comparison(
            comparison_data,
            metrics_to_plot,
            title="Model Comparison",
            save_path=str(output_dir / "model_comparison.png")
        )
        
        print(f"Comparison plots saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Visualize UAV simulation results")
    parser.add_argument("--data", type=str, help="Evaluation data file or directory")
    parser.add_argument("--trajectories", type=str, help="Trajectory directory")
    parser.add_argument("--config", type=str, help="Configuration file for live simulation")
    parser.add_argument("--output", type=str, default="plots", help="Output directory")
    parser.add_argument("--live", action="store_true", help="Start live visualization")
    parser.add_argument("--compare", nargs="+", help="Compare multiple model results")
    
    args = parser.parse_args()
    
    try:
        if args.live and args.config:
            # Live visualization
            print("Starting live visualization...")
            visualize_live_simulation(args.config)
        
        elif args.data:
            # Visualize evaluation results
            print(f"Visualizing data from {args.data}")
            visualize_evaluation_results(args.data, args.output)
        
        elif args.trajectories:
            # Visualize trajectories only
            print(f"Visualizing trajectories from {args.trajectories}")
            trajectories = load_trajectories(args.trajectories)
            
            if trajectories:
                trajectory_plotter = TrajectoryPlotter()
                
                # 3D plot
                fig_3d = trajectory_plotter.plot_3d_trajectories(
                    trajectories,
                    save_path=str(Path(args.output) / "trajectories_3d.png")
                )
                
                # 2D plot
                fig_2d = trajectory_plotter.plot_2d_trajectories(
                    trajectories,
                    save_path=str(Path(args.output) / "trajectories_2d.png")
                )
                
                print(f"Trajectory plots saved to {args.output}")
            else:
                print("No trajectories found")
        
        elif args.compare:
            # Compare multiple models
            print(f"Comparing {len(args.compare)} models")
            
            model_results = {}
            for model_path in args.compare:
                try:
                    data = load_experiment_data(model_path)
                    model_name = Path(model_path).stem
                    model_results[model_name] = data
                except Exception as e:
                    print(f"Failed to load {model_path}: {e}")
            
            if model_results:
                create_comparison_plots(model_results, args.output)
            else:
                print("No valid model results found")
        
        else:
            print("Please specify --data, --trajectories, --live with --config, or --compare")
            return 1
        
        print("Visualization completed successfully!")
        return 0
        
    except Exception as e:
        print(f"Visualization failed: {e}")
        raise


if __name__ == "__main__":
    exit(main())

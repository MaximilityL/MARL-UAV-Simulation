"""
Main trainer class for UAV simulation.
"""

import time
import logging
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass

from ..core.simulation import Simulation, SimulationConfig
from ..core.registry import registry
from .callbacks import Callback


@dataclass
class TrainingConfig:
    """Configuration for training."""
    simulation_config: SimulationConfig
    save_interval: int = 100
    eval_interval: int = 50
    max_training_time: Optional[float] = None
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    tensorboard: bool = True
    wandb: bool = False


class Trainer:
    """Main training orchestrator."""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Training state
        self.current_episode = 0
        self.training_start_time = None
        self.best_performance = float('-inf')
        
        # Callbacks
        self.callbacks: List[Callback] = []
        
        # Metrics tracking
        self.training_metrics: List[Dict[str, Any]] = []
        
        # Setup directories
        self._setup_directories()
    
    def _setup_directories(self):
        """Setup training directories."""
        import os
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        os.makedirs(self.config.log_dir, exist_ok=True)
    
    def add_callback(self, callback: Callback) -> None:
        """Add training callback."""
        self.callbacks.append(callback)
    
    def _trigger_callbacks(self, event: str, **kwargs) -> None:
        """Trigger all callbacks for an event."""
        for callback in self.callbacks:
            getattr(callback, f"on_{event}")(self, **kwargs)
    
    def train(self, num_episodes: int) -> Dict[str, Any]:
        """Run training for specified number of episodes."""
        self.logger.info(f"Starting training for {num_episodes} episodes")
        
        # Initialize simulation
        simulation = Simulation(self.config.simulation_config)
        simulation.setup()
        
        # Training start
        self.training_start_time = time.time()
        self._trigger_callbacks("training_start", simulation=simulation)
        
        try:
            for episode in range(num_episodes):
                self.current_episode = episode
                
                # Episode start
                self._trigger_callbacks("episode_start", episode=episode, simulation=simulation)
                
                # Run episode
                episode_start_time = time.time()
                episode_info = simulation.run_episode(episode)
                episode_time = time.time() - episode_start_time
                
                # Update agent
                if hasattr(simulation.agent, 'update'):
                    update_metrics = simulation.agent.update()
                    episode_info.update(update_metrics)
                
                # Log metrics
                episode_info.update({
                    "episode_time": episode_time,
                    "training_time": time.time() - self.training_start_time
                })
                
                self.training_metrics.append(episode_info)
                
                # Episode end
                self._trigger_callbacks(
                    "episode_end", 
                    episode=episode, 
                    episode_info=episode_info,
                    simulation=simulation
                )
                
                # Save checkpoint
                if episode % self.config.save_interval == 0:
                    self._save_checkpoint(simulation, episode)
                
                # Evaluation
                if episode % self.config.eval_interval == 0:
                    self._evaluate(simulation, episode)
                
                # Check time limit
                if (self.config.max_training_time and 
                    time.time() - self.training_start_time > self.config.max_training_time):
                    self.logger.info("Maximum training time reached")
                    break
        
        finally:
            # Training end
            self._trigger_callbacks("training_end", simulation=simulation)
            simulation.close()
        
        # Return training summary
        return self._get_training_summary()
    
    def _save_checkpoint(self, simulation: Simulation, episode: int) -> None:
        """Save training checkpoint."""
        checkpoint_path = f"{self.config.checkpoint_dir}/checkpoint_episode_{episode}.pth"
        
        if hasattr(simulation.agent, 'save'):
            simulation.agent.save(checkpoint_path)
        
        # Save training state
        import json
        state_path = f"{self.config.checkpoint_dir}/training_state_{episode}.json"
        with open(state_path, 'w') as f:
            json.dump({
                "episode": episode,
                "best_performance": self.best_performance,
                "training_time": time.time() - self.training_start_time if self.training_start_time else 0
            }, f, indent=2)
        
        self.logger.info(f"Checkpoint saved: episode {episode}")
    
    def _evaluate(self, simulation: Simulation, episode: int) -> None:
        """Run evaluation episode."""
        # Set agent to evaluation mode
        if hasattr(simulation.agent, 'eval'):
            simulation.agent.eval()
        
        # Run evaluation episode
        eval_info = simulation.run_episode(episode)
        
        # Update best performance
        avg_reward = eval_info.get("reward", 0)
        if avg_reward > self.best_performance:
            self.best_performance = avg_reward
            # Save best model
            if hasattr(simulation.agent, 'save'):
                simulation.agent.save(f"{self.config.checkpoint_dir}/best_model.pth")
        
        # Restore training mode
        if hasattr(simulation.agent, 'train'):
            simulation.agent.train()
        
        # Log evaluation results
        self.logger.info(f"Evaluation episode {episode}: reward = {avg_reward:.3f}")
        
        # Trigger evaluation callback
        self._trigger_callbacks(
            "evaluation",
            episode=episode,
            eval_info=eval_info,
            simulation=simulation
        )
    
    def _get_training_summary(self) -> Dict[str, Any]:
        """Get training summary."""
        if not self.training_metrics:
            return {}
        
        total_time = time.time() - self.training_start_time if self.training_start_time else 0
        
        # Aggregate metrics
        rewards = [m.get("reward", 0) for m in self.training_metrics]
        episode_times = [m.get("episode_time", 0) for m in self.training_metrics]
        
        summary = {
            "total_episodes": len(self.training_metrics),
            "total_training_time": total_time,
            "best_performance": self.best_performance,
            "final_performance": rewards[-1] if rewards else 0,
            "avg_reward": sum(rewards) / len(rewards) if rewards else 0,
            "avg_episode_time": sum(episode_times) / len(episode_times) if episode_times else 0,
            "episodes_per_hour": len(self.training_metrics) / (total_time / 3600) if total_time > 0 else 0
        }
        
        return summary
    
    def resume_from_checkpoint(self, checkpoint_path: str) -> None:
        """Resume training from checkpoint."""
        import os
        import json
        
        # Find latest training state
        checkpoint_dir = os.path.dirname(checkpoint_path)
        state_files = [f for f in os.listdir(checkpoint_dir) if f.startswith("training_state_")]
        
        if state_files:
            latest_state = max(state_files, key=lambda x: int(x.split("_")[-1].split(".")[0]))
            state_path = os.path.join(checkpoint_dir, latest_state)
            
            with open(state_path, 'r') as f:
                state = json.load(f)
            
            self.current_episode = state["episode"]
            self.best_performance = state["best_performance"]
            
            self.logger.info(f"Resumed from episode {self.current_episode}")
        
        # Load agent weights
        simulation = Simulation(self.config.simulation_config)
        simulation.setup()
        
        if hasattr(simulation.agent, 'load'):
            simulation.agent.load(checkpoint_path)
        
        simulation.close()
        
        self.logger.info(f"Loaded checkpoint: {checkpoint_path}")


class SimpleTrainingCallback(Callback):
    """Simple callback for logging training progress."""
    
    def __init__(self, log_interval: int = 10):
        self.log_interval = log_interval
    
    def on_episode_end(self, trainer: Trainer, episode: int, episode_info: Dict, **kwargs):
        """Log episode results."""
        if episode % self.log_interval == 0:
            reward = episode_info.get("reward", 0)
            length = episode_info.get("length", 0)
            trainer.logger.info(f"Episode {episode}: reward = {reward:.3f}, length = {length}")
    
    def on_training_end(self, trainer: Trainer, **kwargs):
        """Log training summary."""
        summary = trainer._get_training_summary()
        trainer.logger.info("Training completed!")
        trainer.logger.info(f"Total episodes: {summary.get('total_episodes', 0)}")
        trainer.logger.info(f"Best performance: {summary.get('best_performance', 0):.3f}")
        trainer.logger.info(f"Training time: {summary.get('total_training_time', 0):.1f}s")

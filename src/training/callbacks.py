"""
Callback system for training monitoring and intervention.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import time
import json
import os


class Callback(ABC):
    """Abstract base class for training callbacks."""
    
    def on_training_start(self, trainer, **kwargs) -> None:
        """Called at the start of training."""
        pass
    
    def on_episode_start(self, trainer, episode: int, **kwargs) -> None:
        """Called at the start of each episode."""
        pass
    
    def on_episode_end(self, trainer, episode: int, episode_info: Dict, **kwargs) -> None:
        """Called at the end of each episode."""
        pass
    
    def on_evaluation(self, trainer, episode: int, eval_info: Dict, **kwargs) -> None:
        """Called after evaluation episodes."""
        pass
    
    def on_training_end(self, trainer, **kwargs) -> None:
        """Called at the end of training."""
        pass


class TrainingCallback(Callback):
    """Enhanced callback with comprehensive training monitoring."""
    
    def __init__(
        self,
        log_interval: int = 10,
        save_metrics: bool = True,
        metrics_file: str = "training_metrics.json"
    ):
        self.log_interval = log_interval
        self.save_metrics = save_metrics
        self.metrics_file = metrics_file
        self.start_time = None
        
    def on_training_start(self, trainer, **kwargs):
        """Initialize training monitoring."""
        self.start_time = time.time()
        trainer.logger.info("Training started")
        
        if self.save_metrics:
            # Initialize metrics file
            with open(self.metrics_file, 'w') as f:
                json.dump([], f)
    
    def on_episode_end(self, trainer, episode: int, episode_info: Dict, **kwargs):
        """Log episode progress and save metrics."""
        if episode % self.log_interval == 0:
            reward = episode_info.get("reward", 0)
            length = episode_info.get("length", 0)
            elapsed_time = time.time() - self.start_time
            
            trainer.logger.info(
                f"Episode {episode}: reward = {reward:.3f}, "
                f"length = {length}, time = {elapsed_time:.1f}s"
            )
            
            # Log additional metrics if available
            if "agent_rewards" in episode_info:
                agent_rewards = episode_info["agent_rewards"]
                trainer.logger.info(f"  Agent rewards: {[f'{r:.3f}' for r in agent_rewards]}")
            
            if "waypoints_visited" in episode_info:
                waypoints_visited = sum(sum(waypoints) for waypoints in episode_info["waypoints_visited"])
                trainer.logger.info(f"  Waypoints visited: {waypoints_visited}")
        
        # Save metrics to file
        if self.save_metrics:
            self._save_metrics(trainer, episode, episode_info)
    
    def on_evaluation(self, trainer, episode: int, eval_info: Dict, **kwargs):
        """Log evaluation results."""
        reward = eval_info.get("reward", 0)
        success = eval_info.get("success", False)
        
        trainer.logger.info(
            f"Evaluation at episode {episode}: "
            f"reward = {reward:.3f}, success = {success}"
        )
    
    def on_training_end(self, trainer, **kwargs):
        """Final training summary."""
        total_time = time.time() - self.start_time if self.start_time else 0
        summary = trainer._get_training_summary()
        
        trainer.logger.info("=" * 50)
        trainer.logger.info("TRAINING COMPLETED")
        trainer.logger.info("=" * 50)
        trainer.logger.info(f"Total episodes: {summary.get('total_episodes', 0)}")
        trainer.logger.info(f"Total time: {total_time:.1f}s")
        trainer.logger.info(f"Best performance: {summary.get('best_performance', 0):.3f}")
        trainer.logger.info(f"Final performance: {summary.get('final_performance', 0):.3f}")
        trainer.logger.info(f"Episodes per hour: {summary.get('episodes_per_hour', 0):.1f}")
        trainer.logger.info("=" * 50)
    
    def _save_metrics(self, trainer, episode: int, episode_info: Dict):
        """Save episode metrics to file."""
        try:
            # Load existing metrics
            if os.path.exists(self.metrics_file):
                with open(self.metrics_file, 'r') as f:
                    metrics = json.load(f)
            else:
                metrics = []
            
            # Add current episode metrics
            episode_metrics = {
                "episode": episode,
                "timestamp": time.time(),
                **episode_info
            }
            metrics.append(episode_metrics)
            
            # Save updated metrics
            with open(self.metrics_file, 'w') as f:
                json.dump(metrics, f, indent=2)
                
        except Exception as e:
            trainer.logger.warning(f"Failed to save metrics: {e}")


class EarlyStoppingCallback(Callback):
    """Early stopping callback based on performance criteria."""
    
    def __init__(
        self,
        patience: int = 100,
        min_delta: float = 0.01,
        metric: str = "reward",
        mode: str = "max"  # "max" for reward, "min" for loss
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.metric = metric
        self.mode = mode
        self.best_value = None
        self.wait_count = 0
        self.should_stop = False
    
    def on_episode_end(self, trainer, episode: int, episode_info: Dict, **kwargs):
        """Check early stopping criteria."""
        current_value = episode_info.get(self.metric, 0)
        
        if self.best_value is None:
            self.best_value = current_value
            return
        
        # Check if performance improved
        if self.mode == "max":
            improved = current_value > self.best_value + self.min_delta
        else:
            improved = current_value < self.best_value - self.min_delta
        
        if improved:
            self.best_value = current_value
            self.wait_count = 0
            trainer.logger.info(f"New best {self.metric}: {self.best_value:.3f}")
        else:
            self.wait_count += 1
            trainer.logger.info(f"No improvement for {self.wait_count} episodes")
        
        # Check if should stop
        if self.wait_count >= self.patience:
            self.should_stop = True
            trainer.logger.info(f"Early stopping triggered after {episode} episodes")
    
    def on_episode_start(self, trainer, episode: int, **kwargs):
        """Check if training should stop."""
        if self.should_stop:
            raise StopTrainingException("Early stopping triggered")


class StopTrainingException(Exception):
    """Exception to stop training early."""
    pass


class ModelCheckpointCallback(Callback):
    """Enhanced model checkpointing."""
    
    def __init__(
        self,
        checkpoint_dir: str = "checkpoints",
        save_freq: int = 100,
        save_best: bool = True,
        monitor: str = "reward",
        mode: str = "max",
        keep_last: int = 5
    ):
        self.checkpoint_dir = checkpoint_dir
        self.save_freq = save_freq
        self.save_best = save_best
        self.monitor = monitor
        self.mode = mode
        self.keep_last = keep_last
        self.best_value = None
        self.checkpoint_files = []
        
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    def on_episode_end(self, trainer, episode: int, episode_info: Dict, **kwargs):
        """Save model checkpoints."""
        current_value = episode_info.get(self.monitor, 0)
        
        # Regular checkpoint
        if episode % self.save_freq == 0:
            checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_ep{episode}.pth")
            self._save_checkpoint(trainer, checkpoint_path)
            self.checkpoint_files.append(checkpoint_path)
            
            # Clean up old checkpoints
            self._cleanup_checkpoints()
        
        # Best model checkpoint
        if self.save_best:
            if self.best_value is None:
                self.best_value = current_value
                self._save_best_model(trainer, episode)
            else:
                if self.mode == "max" and current_value > self.best_value:
                    self.best_value = current_value
                    self._save_best_model(trainer, episode)
                elif self.mode == "min" and current_value < self.best_value:
                    self.best_value = current_value
                    self._save_best_model(trainer, episode)
    
    def _save_checkpoint(self, trainer, path: str):
        """Save checkpoint."""
        if hasattr(trainer, 'simulation') and hasattr(trainer.simulation.agent, 'save'):
            trainer.simulation.agent.save(path)
    
    def _save_best_model(self, trainer, episode: int):
        """Save best model."""
        best_path = os.path.join(self.checkpoint_dir, "best_model.pth")
        self._save_checkpoint(trainer, best_path)
        
        # Save metadata
        metadata_path = os.path.join(self.checkpoint_dir, "best_model_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump({
                "episode": episode,
                "best_value": self.best_value,
                "monitor": self.monitor,
                "mode": self.mode
            }, f, indent=2)
    
    def _cleanup_checkpoints(self):
        """Remove old checkpoint files."""
        if len(self.checkpoint_files) > self.keep_last:
            files_to_remove = self.checkpoint_files[:-self.keep_last]
            for file_path in files_to_remove:
                try:
                    os.remove(file_path)
                    self.checkpoint_files.remove(file_path)
                except OSError:
                    pass

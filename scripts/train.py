#!/usr/bin/env python3
"""
Training script for UAV simulation framework.

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/training.yaml --resume checkpoints/latest.pth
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
from src.training.trainer import Trainer, TrainingConfig, SimpleTrainingCallback
from src.training.callbacks import ModelCheckpointCallback, EarlyStoppingCallback
from src.training.curriculum import WaypointCurriculum, Curriculum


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


def create_training_config(config) -> TrainingConfig:
    """Create training configuration from config object."""
    from src.core.simulation import SimulationConfig
    
    # Create simulation config
    sim_config = SimulationConfig(
        environment=config.environment.type,
        agent=config.agent.type,
        num_episodes=config.training.num_episodes,
        max_steps=config.environment.max_episode_steps,
        render=config.environment.gui,
        save_freq=config.training.save_interval,
        log_freq=config.training.eval_interval,
        device=config.agent.device
    )
    
    # Create training config
    training_config = TrainingConfig(
        simulation_config=sim_config,
        save_interval=config.training.save_interval,
        eval_interval=config.training.eval_interval,
        max_training_time=config.training.max_training_time,
        checkpoint_dir=config.training.checkpoint_dir,
        log_dir=config.training.log_dir,
        tensorboard=config.training.tensorboard,
        wandb=config.training.wandb
    )
    
    return training_config


def main():
    parser = argparse.ArgumentParser(description="Train UAV simulation agents")
    parser.add_argument("--config", type=str, required=True, help="Configuration file path")
    parser.add_argument("--resume", type=str, help="Resume from checkpoint")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--curriculum", action="store_true", help="Use curriculum learning")
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.debug else "INFO"
    setup_logging(level=log_level, log_dir="logs")
    logger = __import__("logging").getLogger(__name__)
    
    try:
        # Load configuration
        config = load_config(args.config)
        validate_config(config)
        
        logger.info(f"Loaded configuration from {args.config}")
        logger.info(f"Environment: {config.environment.type}")
        logger.info(f"Agent: {config.agent.type}")
        logger.info(f"Training episodes: {config.training.num_episodes}")
        
        # Register framework components
        register_components()
        
        # Create training configuration
        training_config = create_training_config(config)
        
        # Create trainer
        trainer = Trainer(training_config)
        
        # Add callbacks
        trainer.add_callback(SimpleTrainingCallback(log_interval=10))
        trainer.add_callback(ModelCheckpointCallback(
            checkpoint_dir=config.training.checkpoint_dir,
            save_freq=config.training.save_interval,
            save_best=True
        ))
        
        # Add early stopping if configured
        if hasattr(config.training, 'early_stopping') and config.training.early_stopping:
            trainer.add_callback(EarlyStoppingCallback(
                patience=config.training.early_stopping.get('patience', 100),
                min_delta=config.training.early_stopping.get('min_delta', 0.01)
            ))
        
        # Resume from checkpoint if specified
        if args.resume:
            trainer.resume_from_checkpoint(args.resume)
        
        # Setup curriculum learning if requested
        if args.curriculum or config.training.curriculum:
            logger.info("Using curriculum learning")
            curriculum = WaypointCurriculum.create_basic_curriculum()
            
            # Custom training loop with curriculum
            for stage_idx, stage in enumerate(curriculum.stages):
                logger.info(f"Starting curriculum stage {stage_idx + 1}: {stage.name}")
                
                # Update training config with stage parameters
                stage_config = config.copy()
                for key, value in stage.config_updates.items():
                    if hasattr(stage_config.environment, key):
                        setattr(stage_config.environment, key, value)
                
                # Create new training config for this stage
                stage_training_config = create_training_config(stage_config)
                trainer.config = stage_training_config
                
                # Train for this stage
                stage_episodes = min(stage.duration, config.training.num_episodes - trainer.current_episode)
                if stage_episodes > 0:
                    trainer.train(stage_episodes)
                
                # Check if should continue
                if trainer.current_episode >= config.training.num_episodes:
                    break
        else:
            # Regular training
            trainer.train(config.training.num_episodes)
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()

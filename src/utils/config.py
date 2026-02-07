"""
Configuration management for UAV simulation.
"""

import yaml
import json
import os
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class EnvironmentConfig:
    """Environment configuration."""
    type: str = "waypoint"
    num_agents: int = 3
    num_waypoints: int = 5
    waypoint_radius: float = 0.5
    collision_distance: float = 0.3
    max_episode_steps: int = 1000
    gui: bool = False
    workspace_bounds: tuple = ((-2.0, 2.0), (-2.0, 2.0), (0.5, 2.0))


@dataclass
class AgentConfig:
    """Agent configuration."""
    type: str = "mappo"
    obs_dim: int = 20
    action_dim: int = 4
    hidden_dim: int = 256
    num_layers: int = 3
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    buffer_capacity: int = 10000
    device: str = "cpu"


@dataclass
class TrainingConfig:
    """Training configuration."""
    num_episodes: int = 5000
    save_interval: int = 100
    eval_interval: int = 50
    max_training_time: Optional[float] = None
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    tensorboard: bool = True
    wandb: bool = False
    curriculum: bool = False


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    num_episodes: int = 100
    render: bool = False
    save_trajectories: bool = True
    compute_metrics: bool = True
    compare_models: bool = False


@dataclass
class VisualizationConfig:
    """Visualization configuration."""
    plot_3d: bool = True
    plot_rewards: bool = True
    plot_trajectories: bool = True
    live_visualization: bool = False
    save_plots: bool = True
    plot_dir: str = "plots"


@dataclass
class Config:
    """Main configuration class."""
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    
    # Metadata
    name: str = "uav_simulation"
    version: str = "1.0.0"
    description: str = "UAV simulation configuration"
    tags: list = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create config from dictionary."""
        # Handle nested configs
        if 'environment' in config_dict:
            config_dict['environment'] = EnvironmentConfig(**config_dict['environment'])
        if 'agent' in config_dict:
            config_dict['agent'] = AgentConfig(**config_dict['agent'])
        if 'training' in config_dict:
            config_dict['training'] = TrainingConfig(**config_dict['training'])
        if 'evaluation' in config_dict:
            config_dict['evaluation'] = EvaluationConfig(**config_dict['evaluation'])
        if 'visualization' in config_dict:
            config_dict['visualization'] = VisualizationConfig(**config_dict['visualization'])
        
        return cls(**config_dict)


def load_config(config_path: Union[str, Path]) -> Config:
    """
    Load configuration from file.
    
    Args:
        config_path: Path to configuration file (.yaml or .json)
        
    Returns:
        Loaded configuration
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    # Read file based on extension
    with open(config_path, 'r') as f:
        if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
            config_dict = yaml.safe_load(f)
        elif config_path.suffix.lower() == '.json':
            config_dict = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")
    
    return Config.from_dict(config_dict)


def save_config(config: Config, config_path: Union[str, Path]) -> None:
    """
    Save configuration to file.
    
    Args:
        config: Configuration to save
        config_path: Path to save configuration
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    config_dict = config.to_dict()
    
    # Write file based on extension
    with open(config_path, 'w') as f:
        if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
        elif config_path.suffix.lower() == '.json':
            json.dump(config_dict, f, indent=2)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")


def create_default_configs() -> None:
    """Create default configuration files."""
    configs_dir = Path("configs")
    configs_dir.mkdir(exist_ok=True)
    
    # Default configuration
    default_config = Config()
    save_config(default_config, configs_dir / "default.yaml")
    
    # Training configuration
    training_config = Config()
    training_config.training.num_episodes = 10000
    training_config.training.curriculum = True
    training_config.environment.gui = False
    save_config(training_config, configs_dir / "training.yaml")
    
    # Evaluation configuration
    eval_config = Config()
    eval_config.evaluation.num_episodes = 1000
    eval_config.evaluation.render = True
    eval_config.environment.gui = True
    save_config(eval_config, configs_dir / "evaluation.yaml")
    
    # Multi-agent configuration
    multi_agent_config = Config()
    multi_agent_config.environment.num_agents = 5
    multi_agent_config.environment.num_waypoints = 8
    multi_agent_config.agent.hidden_dim = 512
    save_config(multi_agent_config, configs_dir / "multi_agent.yaml")
    
    # Safe environment configuration
    safe_config = Config()
    safe_config.environment.type = "safe"
    safe_config.environment.collision_distance = 0.4
    save_config(safe_config, configs_dir / "safe.yaml")


def merge_configs(base_config: Config, override_config: Dict[str, Any]) -> Config:
    """
    Merge base configuration with override dictionary.
    
    Args:
        base_config: Base configuration
        override_config: Override dictionary
        
    Returns:
        Merged configuration
    """
    base_dict = base_config.to_dict()
    
    def deep_merge(base: Dict, override: Dict) -> Dict:
        """Deep merge two dictionaries."""
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = deep_merge(result[key], value)
            else:
                result[key] = value
        return result
    
    merged_dict = deep_merge(base_dict, override_config)
    return Config.from_dict(merged_dict)


def validate_config(config: Config) -> bool:
    """
    Validate configuration parameters.
    
    Args:
        config: Configuration to validate
        
    Returns:
        True if valid, raises exception if invalid
    """
    # Validate environment
    if config.environment.num_agents <= 0:
        raise ValueError("Number of agents must be positive")
    if config.environment.num_waypoints <= 0:
        raise ValueError("Number of waypoints must be positive")
    if config.environment.collision_distance <= 0:
        raise ValueError("Collision distance must be positive")
    
    # Validate agent
    if config.agent.obs_dim <= 0:
        raise ValueError("Observation dimension must be positive")
    if config.agent.action_dim <= 0:
        raise ValueError("Action dimension must be positive")
    if config.agent.lr_actor <= 0 or config.agent.lr_critic <= 0:
        raise ValueError("Learning rates must be positive")
    
    # Validate training
    if config.training.num_episodes <= 0:
        raise ValueError("Number of training episodes must be positive")
    
    # Validate device
    if config.agent.device not in ["cpu", "cuda"]:
        raise ValueError("Device must be 'cpu' or 'cuda'")
    
    return True

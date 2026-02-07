"""
Logging utilities for UAV simulation.
"""

import logging
import sys
import os
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
import json


def setup_logging(
    level: str = "INFO",
    log_dir: str = "logs",
    log_file: Optional[str] = None,
    console: bool = True,
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files
        log_file: Specific log file name (auto-generated if None)
        console: Whether to log to console
        format_string: Custom format string
        
    Returns:
        Configured logger
    """
    # Create log directory
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    # Generate log file name if not provided
    if log_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"uav_simulation_{timestamp}.log"
    
    log_file_path = log_path / log_file
    
    # Setup format
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    formatter = logging.Formatter(format_string)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # File handler
    file_handler = logging.FileHandler(log_file_path)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    
    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
    
    # Log setup info
    logger = logging.getLogger(__name__)
    logger.info(f"Logging setup complete. Log file: {log_file_path}")
    
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Get logger with specified name.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class StructuredLogger:
    """Structured logger for JSON-formatted logs."""
    
    def __init__(self, name: str, log_file: str):
        self.logger = logging.getLogger(name)
        self.log_file = log_file
        
        # Setup file handler for structured logs
        handler = logging.FileHandler(log_file)
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)
    
    def log(self, level: str, message: str, **kwargs) -> None:
        """Log structured message with additional fields."""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "level": level,
            "message": message,
            **kwargs
        }
        
        # Log as JSON string
        json_message = json.dumps(log_entry)
        getattr(self.logger, level.lower())(json_message)
    
    def info(self, message: str, **kwargs) -> None:
        """Log info message."""
        self.log("INFO", message, **kwargs)
    
    def warning(self, message: str, **kwargs) -> None:
        """Log warning message."""
        self.log("WARNING", message, **kwargs)
    
    def error(self, message: str, **kwargs) -> None:
        """Log error message."""
        self.log("ERROR", message, **kwargs)
    
    def debug(self, message: str, **kwargs) -> None:
        """Log debug message."""
        self.log("DEBUG", message, **kwargs)


class MetricsLogger:
    """Specialized logger for training metrics."""
    
    def __init__(self, log_file: str):
        self.log_file = log_file
        self.metrics_history: list = []
        
        # Ensure log directory exists
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    def log_metrics(self, episode: int, metrics: Dict[str, Any]) -> None:
        """Log metrics for an episode."""
        log_entry = {
            "episode": episode,
            "timestamp": datetime.now().isoformat(),
            **metrics
        }
        
        self.metrics_history.append(log_entry)
        
        # Write to file
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
    
    def get_metrics_history(self) -> list:
        """Get all logged metrics."""
        return self.metrics_history.copy()
    
    def save_summary(self, summary_file: str) -> None:
        """Save metrics summary to file."""
        if not self.metrics_history:
            return
        
        # Compute summary statistics
        numeric_metrics = {}
        for entry in self.metrics_history:
            for key, value in entry.items():
                if isinstance(value, (int, float)) and key not in ["episode"]:
                    if key not in numeric_metrics:
                        numeric_metrics[key] = []
                    numeric_metrics[key].append(value)
        
        summary = {
            "total_episodes": len(self.metrics_history),
            "timestamp": datetime.now().isoformat(),
            "statistics": {}
        }
        
        for metric, values in numeric_metrics.items():
            summary["statistics"][metric] = {
                "mean": sum(values) / len(values),
                "min": min(values),
                "max": max(values),
                "count": len(values)
            }
        
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)


class ProgressLogger:
    """Logger for training progress with ETA estimation."""
    
    def __init__(self, total_episodes: int, log_interval: int = 10):
        self.total_episodes = total_episodes
        self.log_interval = log_interval
        self.start_time = None
        self.logger = logging.getLogger(__name__)
    
    def start(self) -> None:
        """Start progress tracking."""
        self.start_time = datetime.now()
        self.logger.info(f"Starting training for {self.total_episodes} episodes")
    
    def update(self, episode: int, metrics: Dict[str, Any]) -> None:
        """Update progress."""
        if episode % self.log_interval == 0:
            elapsed = datetime.now() - self.start_time
            episodes_per_sec = episode / elapsed.total_seconds() if elapsed.total_seconds() > 0 else 0
            
            if episodes_per_sec > 0:
                remaining_episodes = self.total_episodes - episode
                eta_seconds = remaining_episodes / episodes_per_sec
                eta = str(eta_seconds).split('.')[0]
            else:
                eta = "Unknown"
            
            # Format metrics
            metric_str = ", ".join([f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}" 
                                  for k, v in metrics.items()])
            
            progress_pct = (episode / self.total_episodes) * 100
            self.logger.info(
                f"Progress: {episode}/{self.total_episodes} ({progress_pct:.1f}%) - "
                f"ETA: {eta}s - {metric_str}"
            )
    
    def finish(self) -> None:
        """Finish progress tracking."""
        if self.start_time:
            total_time = datetime.now() - self.start_time
            self.logger.info(f"Training completed in {total_time}")
            self.logger.info(f"Average: {self.total_episodes / total_time.total_seconds():.2f} episodes/sec")


def configure_wandb(config: Dict[str, Any]) -> None:
    """Configure Weights & Biases logging."""
    try:
        import wandb
        
        wandb.init(
            project=config.get("project", "uav-simulation"),
            config=config,
            tags=config.get("tags", [])
        )
        
        logging.getLogger(__name__).info("Wandb logging configured")
        
    except ImportError:
        logging.getLogger(__name__).warning("Wandb not available. Install with: pip install wandb")


def configure_tensorboard(log_dir: str) -> None:
    """Configure TensorBoard logging."""
    try:
        from torch.utils.tensorboard import SummaryWriter
        
        writer = SummaryWriter(log_dir)
        logging.getLogger(__name__).info(f"TensorBoard logging configured: {log_dir}")
        
        return writer
        
    except ImportError:
        logging.getLogger(__name__).warning("TensorBoard not available. Install with: pip install tensorboard")
        return None

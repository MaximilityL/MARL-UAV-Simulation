"""
UAV Simulation Framework

A modular framework for multi-agent UAV simulation and training.
Supports various environments, agents, and training algorithms.
"""

__version__ = "1.0.0"
__author__ = "UAV Simulation Framework Team"

from .core import Simulation, Experiment, Registry
from .environments import BaseEnvironment, WaypointEnvironment
from .agents import BaseAgent, MAPPOAgent

__all__ = [
    "Simulation",
    "Experiment", 
    "Registry",
    "BaseEnvironment",
    "WaypointEnvironment",
    "BaseAgent",
    "MAPPOAgent"
]

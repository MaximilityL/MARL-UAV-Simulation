"""
UAV Simulation Framework

A modular framework for multi-agent UAV simulation and training.
Supports various environments, agents, and training algorithms.
"""

__version__ = "2.1.0"
__author__ = "UAV Simulation Framework Team"

try:
    from .core import Simulation, Experiment, Registry
except ImportError:
    Simulation = None
    Experiment = None
    Registry = None

try:
    from .environments import BaseEnvironment, WaypointEnvironment
except ImportError:
    BaseEnvironment = None
    WaypointEnvironment = None

try:
    from .agents import BaseAgent, MAPPOAgent
except ImportError:
    BaseAgent = None
    MAPPOAgent = None

__all__ = [
    "Simulation",
    "Experiment", 
    "Registry",
    "BaseEnvironment",
    "WaypointEnvironment",
    "BaseAgent",
    "MAPPOAgent"
]

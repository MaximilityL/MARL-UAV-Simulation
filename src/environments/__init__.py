"""
Environment modules for UAV simulation.
"""

from .base_env import BaseEnvironment
from .waypoint_env import WaypointEnvironment

try:
    from .safe_env import SafeEnvironment
except ImportError:
    SafeEnvironment = None

__all__ = ["BaseEnvironment", "WaypointEnvironment"]
if SafeEnvironment is not None:
    __all__.append("SafeEnvironment")

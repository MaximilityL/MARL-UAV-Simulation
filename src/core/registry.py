"""
Registry for managing environments, agents, and configurations.
"""

from typing import Dict, Type, Any, Optional
import importlib
import inspect


class Registry:
    """Central registry for framework components."""
    
    def __init__(self):
        self._environments: Dict[str, Type] = {}
        self._agents: Dict[str, Type] = {}
        self._trainers: Dict[str, Type] = {}
        self._evaluators: Dict[str, Type] = {}
    
    def register_environment(self, name: str, env_class: Type):
        """Register an environment class."""
        self._environments[name] = env_class
    
    def register_agent(self, name: str, agent_class: Type):
        """Register an agent class."""
        self._agents[name] = agent_class
    
    def register_trainer(self, name: str, trainer_class: Type):
        """Register a trainer class."""
        self._trainers[name] = trainer_class
    
    def register_evaluator(self, name: str, evaluator_class: Type):
        """Register an evaluator class."""
        self._evaluators[name] = evaluator_class
    
    def get_environment(self, name: str) -> Optional[Type]:
        """Get registered environment class."""
        return self._environments.get(name)
    
    def get_agent(self, name: str) -> Optional[Type]:
        """Get registered agent class."""
        return self._agents.get(name)
    
    def get_trainer(self, name: str) -> Optional[Type]:
        """Get registered trainer class."""
        return self._trainers.get(name)
    
    def get_evaluator(self, name: str) -> Optional[Type]:
        """Get registered evaluator class."""
        return self._evaluators.get(name)
    
    def list_environments(self) -> list:
        """List all registered environments."""
        return list(self._environments.keys())
    
    def list_agents(self) -> list:
        """List all registered agents."""
        return list(self._agents.keys())
    
    def list_trainers(self) -> list:
        """List all registered trainers."""
        return list(self._trainers.keys())
    
    def list_evaluators(self) -> list:
        """List all registered evaluators."""
        return list(self._evaluators.keys())


# Global registry instance
registry = Registry()

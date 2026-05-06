"""
Base task interface for motor skill learning simulations.

This module defines the abstract base class that all task implementations
must follow, ensuring consistent interfaces across different motor learning
tasks (skittles, cursor, arc).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ..utils.typing import Action, TrialResult


@dataclass
class TaskConfiguration:
    """
    Base configuration for all tasks.
    
    Attributes:
        name: Task identifier.
        action_dim: Dimensionality of action space.
        reward_type: Type of reward function.
        physics_params: Physics simulation parameters (as needed).
        policy_params: Policy-specific parameters.
    """
    name: str
    action_dim: int
    reward_type: str = "distance"
    physics_params: Dict[str, float] = field(default_factory=dict)
    policy_params: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'TaskConfiguration':
        """Create configuration from dictionary."""
        return cls(
            name=d.get('name', 'unknown'),
            action_dim=d.get('action_dim', 2),
            reward_type=d.get('reward_type', 'distance'),
            physics_params=d.get('physics_params', {}),
            policy_params=d.get('policy_params', {})
        )


class BaseTask(ABC):
    """
    Abstract base class for all motor learning task simulations.
    
    Defines the common interface that all task implementations must follow.
    Tasks are environments in which the agent (policy) performs actions
    and receives rewards (or costs) based on task performance.
    
    Core Responsibilities:
    ====================
    1. Action space definition (dimensionality, bounds)
    2. Reward function (computing task-specific performance metric)
    3. State representation (task context, if any)
    4. Simulation of action outcomes
    5. Task-specific analysis utilities
    
    Attributes:
        config: Task configuration object.
        name: Task name/identifier.
        np_random: Numpy random generator (for reproducibility).
        
    Example:
        >>> task = SkittlesTask()
        >>> config = task.get_configuration()
        >>> action = task.sample_random_action()
        >>> reward = task.compute_reward(action)
    """
    
    def __init__(self, 
                 seed: Optional[int] = None,
                 **config_kwargs):
        """
        Initialize task simulation.
        
        Args:
            seed: Optional random seed for reproducibility.
            **config_kwargs: Task-specific configuration parameters.
        """
        self.seed = seed
        if seed is not None:
            self.np_random = np.random.RandomState(seed)
        else:
            self.np_random = np.random.RandomState()
        
        # Initialize with base configuration, overridden by subclass
        self._config = TaskConfiguration(
            name=self.__class__.__name__,
            action_dim=self.get_action_dimensionality(),
            **config_kwargs
        )
    
    @abstractmethod
    def get_action_dimensionality(self) -> int:
        """
        Return the dimensionality of the action space.
        
        This defines how many action parameters are optimized.
        
        Returns:
            Integer action dimension.
        """
        pass
    
    @abstractmethod
    def compute_reward(self, action: Action) -> float:
        """
        Compute reward for a given action.
        
        The reward signal guides policy learning. Better actions
        receive higher (or less negative) rewards.
        
        Args:
            action: Action to evaluate.
            
        Returns:
            Scalar reward value.
        """
        pass
    
    @abstractmethod
    def compute_reward_jacobian(self, action: Action) -> np.ndarray:
        """
        Compute gradient of reward w.r.t. action parameters.
        
        Used for gradient checking and debugging. Not used in
        policy-gradient learning (which is gradient-free).
        
        Args:
            action: Action to compute gradient for.
            
        Returns:
            Gradient vector, shape (action_dim,).
        """
        pass
    
    @abstractmethod
    def get_task_parameters(self) -> Dict[str, Any]:
        """
        Return task-specific parameters affecting reward.
        
        For example, skittles task returns skittle position,
        cursor task returns target locations, etc.
        
        Returns:
            Dictionary of relevant parameters.
        """
        pass
    
    @abstractmethod
    def get_state_dependent_policy_params(self) -> bool:
        """
        Return whether this task uses state-dependent policies.
        
        Some tasks (like cursor) require policies that vary with
        task state (e.g., target angle). Others (like skittles)
        use state-independent policies.
        """
        pass
    
    def sample_random_action(self) -> Action:
        """
        Sample a random action from the task's action space.
        
        Useful for initial exploration or baseline comparison.
        
        Returns:
            Random Action instance.
        """
        return Action(values=self.np_random.randn(self.get_action_dimensionality()))
    
    def initialize_policy(self, initial_variance: float = 1.0) -> Dict[str, Any]:
        """
        Return initial policy parameters for this task.
        
        Args:
            initial_variance: Initial exploration variance.
            
        Returns:
            Dictionary of initial policy parameters.
        """
        return {
            'init_mean': np.zeros(self.get_action_dimensionality()),
            'init_variance': np.full(self.get_action_dimensionality(), initial_variance),
        }
    
    @property
    def config(self) -> TaskConfiguration:
        """Task configuration."""
        return self._config
    
    def get_metadata(self) -> Dict[str, Any]:
        """
        Get task metadata for logging/saving.
        
        Returns:
            Dictionary of task metadata.
        """
        return {
            'task_name': self._config.name,
            'action_dim': self._config.action_dim,
            'reward_type': self._config.reward_type,
            'seed': self.seed
        }
    
    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}(action_dim={self.get_action_dimensionality()})"


class TaskFactory:
    """
    Factory class for creating and managing task instances.
    
    Provides a convenient interface for instantiating tasks
    and retrieving task-specific configurations.
    """
    
    _tasks: Dict[str, type] = {}
    
    @classmethod
    def register(cls, name: str, task_class: type) -> None:
        """Register a task class for creation."""
        cls._tasks[name] = task_class
    
    @classmethod
    def create(cls, name: str, **kwargs) -> BaseTask:
        """
        Create a task by name.
        
        Args:
            name: Task name ('skittles', 'cursor', 'arc').
            **kwargs: Task-specific parameters.
            
        Returns:
            Instance of requested task.
        """
        if name not in cls._tasks:
            raise ValueError(f"Unknown task: {name}. Available: {list(cls._tasks.keys())}")
        
        return cls._tasks[name](**kwargs)
    
    @classmethod
    def list_tasks(cls) -> List[str]:
        """List all registered task names."""
        return list(cls._tasks.keys())


# Register default tasks
from .skittles import SkittlesTask
from .cursor import CursorTask  
from .arc import ArcTask

TaskFactory.register('skittles', SkittlesTask)
TaskFactory.register('cursor', CursorTask)
TaskFactory.register('arc', ArcTask)


def get_task_by_name(name: str, **kwargs) -> BaseTask:
    """
    Convenience function to get a task by name.
    
    Args:
        name: Task name.
        **kwargs: Additional task parameters.
        
    Returns:
        Task instance.
    """
    return TaskFactory.create(name, **kwargs)

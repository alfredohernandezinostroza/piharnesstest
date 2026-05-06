"""
Task module for motor skill learning environments.

This module defines the base interface for learning tasks and provides
implementations for:
- Skittles: Ball-throwing task to topple a skittle
- Cursor: Bimanual cursor control with non-intuitive mapping
- Arc: Precision trajectory task through arc-shaped channel
"""

from .base import BaseTask, TaskFactory
from .skittles import SkittlesTask
from .cursor import CursorTask
from .arc import ArcTask

__all__ = [
    "BaseTask",
    "TaskFactory",
    "SkittlesTask",
    "CursorTask",
    "ArcTask",
    "get_task_by_name",
]


def get_task_by_name(name: str, **kwargs) -> BaseTask:
    """
    Factory function to get a task by name.
    
    Args:
        name: Task name ('skittles', 'cursor', 'arc').
        **kwargs: Additional task-specific parameters.
        
    Returns:
        Configured task instance.
        
    Raises:
        ValueError: If task name is unknown.
    """
    task_map = {
        "skittles": SkittlesTask,
        "cursor": CursorTask,
        "arc": ArcTask,
    }
    
    if name not in task_map:
        raise ValueError(
            f"Unknown task '{name}'. Available tasks: {list(task_map.keys())}"
        )
    
    return task_map[name](**kwargs)

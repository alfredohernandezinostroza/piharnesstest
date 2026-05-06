"""
Training utilities for policy-gradient learning.

Common utility functions for training loops, checkpointing,
and experiment tracking.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Dict


@dataclass
class TrainingConfiguration:
    """
    Complete training configuration.
    
    Attributes:
        learning_rate_mean: Learning rate for mean updates.
        learning_rate_var: Learning rate for log-variance updates.
        ppo_epsilon: PPO-style constraint parameter.
        baseline_beta: Baseline smoothing parameter.
        seed: Random seed.
    """
    learning_rate_mean: float = 0.1
    learning_rate_var: float = 0.1
    ppo_epsilon: float = 0.1
    baseline_beta: float = 0.95
    seed: int = 42
    
    @classmethod
    def from_dict(cls, d: Dict) -> 'TrainingConfiguration':
        """Create from dictionary."""
        return cls(
            learning_rate_mean=d.get('learning_rate_mean', 0.1),
            learning_rate_var=d.get('learning_rate_var', 0.1),
            ppo_epsilon=d.get('ppo_epsilon', 0.1),
            baseline_beta=d.get('baseline_beta', 0.95),
            seed=d.get('seed', 42)
        )
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'learning_rate_mean': self.learning_rate_mean,
            'learning_rate_var': self.learning_rate_var,
            'ppo_epsilon': self.ppo_epsilon,
            'baseline_beta': self.baseline_beta,
            'seed': self.seed
        }
    
    
def create_experiment_config_dict(task_name: str, n_trials: int) -> Dict:
    """
    Create default experiment configuration for a task.
    
    Args:
        task_name: Task name ('skittles', 'cursor', 'arc').
        n_trials: Number of training trials.
        
    Returns:
        Configuration dictionary.
    """
    config_map = {
        'skittles': {
            'learning_rate_mean': 0.07,
            'learning_rate_var': 0.07,
            'n_trials': 2000,
            'action_dim': 2
        },
        'cursor': {
            'learning_rate_mean': 0.1,
            'learning_rate_var': 0.02,
            'n_trials': 2500,
            'action_dim': 4
        },
        'arc': {
            'learning_rate_mean': 0.2,
            'learning_rate_var': 0.2,
            'n_trials': 1000,
            'action_dim': 12
        }
    }
    
    return {
        'task': task_name,
        'training': {
            'learning_rate_mean': config_map[task_name]['learning_rate_mean'],
            'learning_rate_var': config_map[task_name]['learning_rate_var'],
            'ppo_epsilon': 0.1,
            'baseline_beta': 0.95,
        },
        'task_params': {
            'n_trials': n_trials,
            'action_dim': config_map[task_name]['action_dim']
        }
    }


class SimpleLogger:
    """Simple console logger for training progress."""
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self._trial_count = 0
    
    def log(self, message: str, trial: int = None) -> None:
        """Print log message."""
        if self.verbose and trial is not None:
            self._trial_count = trial
        if self.verbose:
            print(f"[Trial {trial}] {message}")


class ProgressTracker:
    """Track learning progress statistics."""
    
    def __init__(self, window: int = 100):
        """
        Initialize progress tracker.
        
        Args:
            window: Rolling window size for statistics.
        """
        self.window = window
        self._rewards: List[float] = []
        self._learning_rates: List[float] = []
    
    def record(self, reward: float, learning_rate: float = 0.1) -> None:
        """Record reward and learning rate."""
        self._rewards.append(reward)
        self._learning_rates.append(learning_rate)
        
        # Keep rolling window
        if len(self._rewards) > self.window:
            self._rewards.pop(0)
            self._learning_rates.pop(0)
    
    def get_mean_reward(self) -> float:
        """Get mean reward over window."""
        if not self._rewards:
            return 0.0
        return np.mean(self._rewards)
    
    def get_std_reward(self) -> float:
        """Get std of rewards over window."""
        if len(self._rewards) < 2:
            return 0.0
        return np.std(self._rewards)
    
    def get_improvement_rate(self) -> float:
        """Estimate learning/improvement rate."""
        if len(self._rewards) < 2:
            return 0.0
        return np.mean(np.diff(self._rewards[-self.window:]))
    
    def get_history(self) -> List[float]:
        """Get full reward history."""
        return self._rewards.copy()


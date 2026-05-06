"""
De Novo Cursor Control Task

Bimanual cursor control task where participants learn a non-intuitive mapping
between hand movements and cursor position. Uses state-dependent policy with
von Mises basis functions.

Action Space: 4D [left_x, left_y, right_x, right_y]
Reward: -distance from cursor to target
"""

from __future__ import annotations
import numpy as np
from typing import Tuple, Dict, Any
from scipy.special import i0

from .base import BaseTask, TaskConfiguration


class CursorTask(BaseTask):
    """
    Simulator for de novo bimanual cursor control.
    
    Participants use left and right hands to control a cursor through a
    non-intuitive mapping. Requires learning the controller.
    
    Policy: State-dependent via von Mises basis functions
    """
    
    def __init__(self,
                 n_basis_functions: int = 31,
                 kappa: float = 5.0,
                 target_distance: float = 0.12,
                 seed: int = None):
        """Initialize cursor control task."""
        super().__init__(seed=seed)
        self.n_basis = n_basis_functions
        self.kappa = kappa
        self.target_distance = target_distance
        
        # Action space is 4D (left/right x/y)
        self._action_dim = 4
        
        # Initialize weights for basis function controller
        self._weights = np.random.randn(self._action_dim, self._action_dim * self._basis_count // self._action_dim) * 0.1
    
    def _initialize_basis_functions(self, n_targets: int = 31) -> None:
        """Initialize von Mises basis function centers."""
        angles = np.linspace(0, 2 * np.pi, n_targets, endpoint=False)
        self._basis_angles = angles
        self._basis_means = np.column_stack([np.cos(angles), np.sin(angles)])
    
    def get_action_dimensionality(self) -> int:
        return self._action_dim
    
    def compute_reward(self, action):
        """Compute reward as negative distance to target."""
        target = np.array([1.0, 0.0])  # Example target
        cursor_x = 0.5 * (action.values[0] + action.values[2])
        cursor_y = 0.5 * (action.values[1] + action.values[3])
        distance = np.sqrt((cursor_x - target[0])**2 + (cursor_y - target[1])**2)
        return -distance
    
    def compute_reward_jacobian(self, action):
        h = 1e-5
        grad = np.zeros(4)
        for i in range(4):
            action_plus = action.values.copy() + np.eye(4)[i] * h
            action_minus = action.values.copy() - np.eye(4)[i] * h
            grad[i] = (self.compute_reward(type('Action', (), {'values': action_plus})()) -
                      self.compute_reward(type('Action', (), {'values': action_minus})())) / (2*h)
        return grad
    
    def get_task_parameters(self):
        return {
            'n_basis_functions': self.n_basis,
            'kappa': self.kappa,
            'target_distance': self.target_distance
        }
    
    def get_state_dependent_policy_params(self):
        return True
    

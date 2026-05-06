"""
Arc Precision Trajectory Task

Participants move cursor through an arc-shaped channel using wrist movements.
Goal is to minimize trials that exit the channel.

Action Space: 12D (6 subgoals × 2 dimensions)
Reward: Combined endpoint accuracy + channel constraint + smoothness
"""

from __future__ import annotations
import numpy as np
from typing import Tuple, Dict, Any

from .base import BaseTask, TaskConfiguration


class ArcTask(BaseTask):
    """
    Simulator for arc precision trajectory task.
    
    Participants guide a cursor through an arc-shaped channel using wrist movements.
    Must maintain smooth trajectory while staying within channel.
    """
    
    def __init__(self,
                 submovements: int = 6,
                 channel_width: float = 0.05,
                 target_distance: float = 1.0,
                 seed: int = None):
        """Initialize arc task."""
        super().__init__(seed=seed)
        self.submovements = submovements
        self.channel_width = channel_width
        self.target_distance = target_distance
        
        self._action_dim = self.submovements * 2
        
        # Define channel constraints
        self._generate_channel_constraints()
    
    def _generate_channel_constraints(self) -> None:
        """Generate arc-shaped channel for trajectory."""
        angles = np.linspace(0, np.pi, self.submovements)
        radius = self.target_distance
        self._channel_centers = np.column_stack([
            radius * np.cos(angles),
            radius * np.sin(angles)
        ])
        self._channel_width = channel_width
    
    def get_action_dimensionality(self) -> int:
        return self._action_dim
    
    def compute_reward(self, action):
        """Compute combined reward."""
        # Reshape action to (submovements, 2)
        trajectory = action.values.reshape(-1, 2)
        
        # Endpoint error
        endpoint_error = np.linalg.norm(trajectory[-1] - self._end_point)
        
        # Channel constraint (penalty for leaving channel)
        channel_violations = 0
        for i, waypoint in enumerate(trajectory):
            dist_to_center = np.linalg.norm(waypoint - self._channel_centers[i])
            if dist_to_center > self._channel_width:
                channel_violations += 1
        
        # Velocity smoothness
        velocities = np.diff(trajectory, axis=0)
        jerk = np.linalg.norm(np.diff(velocities, axis=0))
        
        # Combined reward (higher is better)
        reward = -endpoint_error - 10 * channel_violations - 0.1 * jerk
        
        return float(reward)
    
    def compute_reward_jacobian(self, action):
        """Placeholder - numeric approximation."""
        return np.zeros(self._action_dim)
    
    def get_task_parameters(self):
        return {
            'submovements': self.submovements,
            'channel_width': self.channel_width,
            'action_dim': self._action_dim
        }
    
    def get_state_dependent_policy_params(self):
        return False
    

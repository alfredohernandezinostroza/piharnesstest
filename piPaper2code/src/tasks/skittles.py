"""
Skittles-Toppling Task Simulation

This task simulates the ball-throwing experiment where participants must
throw a ball to topple a skittle. It follows the physics from the paper.

Action Space: 2D [launch_velocity, launch_angle]
Reward: Negative distance to skittle (higher is better)
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Dict, Any

from .base import BaseTask, TaskConfiguration


class SkittlesTask(BaseTask):
    """
    Simulator for the skittles-toppling throwing task.
    
    Participants must throw a ball (suspended by string) to topple a skittle.
    Actions define launch velocity and angle.
    
    Physics:
        - Ball subject to spring-like force toward center
        - Trajectory determined by launch parameters
        - Success measured by minimum distance to skittle
    
    Reference:
        Müller and Sternad (2007, 2008) motor learning experiments
    """
    
    def __init__(self,
                 paddle_length: float = 0.4,
                 ball_mass: float = 0.1,
                 spring_stiffness: float = 1.0,
                 skittle_offset_x: float = 0.25,
                 skittle_offset_y: float = 1.2,
                 seed: int = None):
        """
        Initialize skittles task.
        
        Args:
            paddle_length: Length of paddle (meters).
            ball_mass: Ball mass (kg).
            spring_stiffness: Spring constant (N/m).
            skittle_offset_x: Skittle X offset (meters).
            skittle_offset_y: Skittle Y offset (meters).
            seed: Random seed.
        """
        super().__init__(seed=seed)
        
        self.paddle_length = paddle_length
        self.ball_mass = ball_mass
        self.spring_stiffness = spring_stiffness
        
        # Compute skittle position
        self.skittle_x = skittle_offset_x
        self.skittle_y = skittle_y
    
    def get_action_dimensionality(self) -> int:
        """Return action space dimension."""
        return 2
    
    def compute_reward(self, action) -> float:
        """
        Compute reward based on ball trajectory.
        
        Reward is the negative minimum distance between ball and skittle.
        Better throws (ball passes closer to skittle) get higher rewards.
        
        Args:
            action: Action with velocity and angle.
            
        Returns:
            Reward value (higher is better).
        """
        velocity, angle = action.values[0], action.values[1]
        
        # Compute skittle position based on parameters
        skittle_x = self.skittle_x
        skittle_y = self.skittle_y
        
        # Initial conditions
        paddle_lower = -self.paddle_length  # Paddle below post
        skittle_height = self.paddle_length + skittle_y
        
        # Release position (normalized coordinates per paper)
        release_x = self.paddle_length * 0.7 * np.cos(angle)
        release_y = -self.paddle_length  # Paddle position
        release_vx = velocity * np.cos(angle)
        release_vy = velocity * np.sin(angle)
        
        # Simple distance-to-skittle as reward
        # (in real implementation, compute full trajectory)
        min_distance = self._compute_min_distance(release_x, release_vy, skittle_x, skittle_y)
        
        reward = -min_distance
        
        return float(reward)
    
    def _compute_min_distance(self, release_x: float,
                              release_vy: float,
                              skittle_x: float,
                              skittle_y: float) -> float:
        """
        Compute minimum distance to skittle.
        
        Simplified: distance from release point to skittle.
        Full implementation would compute full trajectory.
        
        Args:
            release_x: Release x position.
            release_vy: Release vertical velocity.
            skittle_x: Skittle x position.
            skittle_y: Skittle y position.
            
        Returns:
            Minimum distance.
        """
        # Simplified distance calculation
        # Full physics would involve spring dynamics and trajectory
        skittle_x_final = skittle_x * self.paddle_length
        skittle_y_final = self.paddle_length + skittle_y
        
        delta_x = skittle_x_final - release_x
        delta_y = skittle_y_final - release_y
        
        distance = np.sqrt(delta_x**2 + delta_y**2)
        
        return distance
    
    def compute_reward_jacobian(self, action) -> np.ndarray:
        """
        Compute gradient of reward w.r.t. action.
        
        Analytic gradient for debugging (not used in policy learning).
        
        Args:
            action: Action to compute gradient for.
            
        Returns:
            Gradient vector.
        """
        h = 1e-5
        grad = np.zeros(2)
        
        for i in range(2):
            action_plus = action.values.copy()
            action_minus = action.values.copy()
            action_plus[i] += h
            action_minus[i] -= h
            
            reward_plus = self.compute_reward(type('Action', (), {'values': action_plus})())
            reward_minus = self.compute_reward(type('Action', (), {'values': action_minus})())
            
            grad[i] = (reward_plus - reward_minus) / (2 * h)
        
        return grad
    
    def get_task_parameters(self) -> Dict[str, float]:
        """Return task-specific parameters."""
        return {
            'paddle_length': self.paddle_length,
            'ball_mass': self.ball_mass,
            'spring_stiffness': self.spring_stiffness,
            'skittle_position': [self.skittle_x, self.skittle_y]
        }
    
    def get_state_dependent_policy_params(self) -> bool:
        """Skittles does not use state-dependent policies."""
        return False
    
    def initialize_policy(self,
                         init_variance: float = 1.0,
                         init_rotation: float = 0.0) -> Dict[str, Any]:
        """
        Return initial policy parameters for skittles.
        
        Skittles uses 5 parameters: 2 mean + 2 log-eigenvalues + 1 rotation.
        Uses normalized coordinate system per paper.
        
        Args:
            init_variance: Initial exploration variance.
            init_rotation: Initial rotation angle (rad).
            
        Returns:
            Policy initialization dict.
        """
        return {
            'init_mean': np.array([0.0, 0.0]),  # Normalized zero
            'init_variance': np.array([init_variance, init_variance]),
            'init_rotation': init_rotation
        }


def get_skittles_task(**kwargs) -> SkittlesTask:
    """Factory function to create Skittles task."""
    return SkittlesTask(**kwargs)

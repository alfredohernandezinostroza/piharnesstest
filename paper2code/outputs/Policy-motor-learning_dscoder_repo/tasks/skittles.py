## tasks/skittles.py
"""
Skittles Task Simulation Module

This module implements the virtual skiGles toppling task as described in:
"Policy-Gradient Reinforcement Learning as a General Theory of Practice-Based Motor Skill Learning"

The task simulates a throwing game where participants must aim a virtual ball
to topple a skittle while avoiding a central obstacle. The ball's motion
follows spring-like dynamics toward the center.

Based on the paper section "Applica7on to a ski9les-toppling throwing task"
and "Ski9les task model" from Annex.
"""

import numpy as np
import torch
from typing import Dict, Tuple, Optional, NamedTuple
from dataclasses import dataclass
import logging

# Configure module logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Trajectory:
    """
    Data class to store ball trajectory information.
    
    Attributes:
        time_points: numpy array of time values during trajectory
        positions: numpy array of (x, y) positions at each time point
    """
    time_points: np.ndarray
    positions: np.ndarray


@dataclass
class PhysicsParameters:
    """
    Data class for task physics parameters.
    
    Attributes:
        paddle_length: length of launching paddle in meters (default: 0.4)
        ball_mass: mass of ball in kg (default: 0.1)
        spring_stiffness: stiffness of spring-like attraction in N/m (default: 1.0)
        skittle_offset_x: x displacement of skittle from center (default: 0.25)
        skittle_offset_y: y displacement of skittle from center (default: 1.2)
    """
    paddle_length: float = 0.4
    ball_mass: float = 0.1
    spring_stiffness: float = 1.0
    skittle_offset_x: float = 0.25
    skittle_offset_y: float = 1.2


class SkittlesSimulation:
    """
    Skittles Task Simulation Class
    
    Implements the skiGles toppling throwing task physics and reward computation.
    The ball is launched from a paddle and follows spring-dynamics toward
    the central post while attempting to hit a skittle.
    
    Based on paper section in "Ski9les task model" and config.yaml:
    - config.yaml tasks.skittles.physics_params
    - config.yaml tasks.skittles.action_space.dim
    - config.yaml training.learning_rates.skittles
    """
    
    def __init__(self, physics_params: Optional[Dict] = None,
                 config: Optional[Dict] = None) -> None:
        """
        Initialize the Skittles task simulation.
        
        Args:
            physics_params: Dictionary of physics parameters (optional, defaults used)
            config: Configuration dictionary (optional, uses config.yaml defaults)
        """
        # Extract physics parameters from dict with defaults
        self.physics = PhysicsParameters(
            paddle_length=float(self._get_param(physics_params, 'paddle_length', 0.4)),
            ball_mass=float(self._get_param(physics_params, 'ball_mass', 0.1)),
            spring_stiffness=float(self._get_param(physics_params, 'spring_stiffness', 1.0)),
            skittle_offset_x=float(self._get_param(physics_params, 'skittle_offset_x', 0.25)),
            skittle_offset_y=float(self._get_param(physics_params, 'skittle_offset_y', 1.2))
        )
        
        # Compute oscillation frequency ω = sqrt(k/m) from paper Eq.
        self.omega = np.sqrt(self.physics.spring_stiffness / self.physics.ball_mass)
        
        # Skittle position (from paddle location 1.3m below center)
        self.skittle_x = self.physics.skittle_offset_x
        self.skittle_y = self.physics.skittle_offset_y - 1.3  # offset from lower point
        
        # Initialize trajectory storage
        self._last_trajectory: Optional[Trajectory] = None
        
        logger.info(
            f"SkittlesSimulation initialized: ball_mass={self.physics.ball_mass}kg, "
            f"spring_k={self.physics.spring_stiffness}N/m, skittle@({self.skittle_x}, {self.skittle_y})m"
        )
    
    def _get_param(self, params: Optional[Dict], key: str, default) -> float:
        """Helper to safely get parameter from dict with type conversion."""
        if params is None:
            return default
        return params.get(key, default)
    
    def step(self, velocity: float, angle: float, 
             dt: float = 0.001) -> np.ndarray:
        """
        Simulate a single trial launch and compute trajectory.
        
        Launches a ball from paddle with given velocity and angle,
        simulates physics over time, and returns trajectory points.
        
        Args:
            velocity: float - initial launch velocity of the ball
            angle: float - launch angle in radians
            dt: float - time step for simulation (default: 1ms)
            
        Returns:
            np.ndarray: final minimum distance to skittle (float)
        """
        # Convert to numpy for physics calculations
        velocity = float(velocity)
        angle = float(angle)
        
        # Calculate initial release position and velocity from paper Eq.
        l = self.physics.paddle_length
        x0 = np.array([
            l * np.cos(angle) + l * np.sin(angle),
            -l * np.sin(angle) + l * np.cos(angle)
        ])
        xd0 = np.array([
            velocity * np.sin(angle),
            velocity * np.cos(angle)
        ])
        
        # Simulate trajectory with spring dynamics
        # Ball dynamics: x'' + ω²x = 0 where ω = sqrt(k/m)
        time_points, positions = self._simulate_trajectory(x0, xd0, dt=dt)
        
        # Calculate minimum distance to skittle
        min_distance = self._compute_min_distance(positions)
        
        # Store last trajectory for analysis
        self._last_trajectory = Trajectory(time_points, positions)
        
        logger.debug(
            f"Trial complete: v={velocity:.2f}, θ={angle:.2f}rad, "
            f"min_dist={min_distance:.3f}m"
        )
        
        return min_distance
    
    def _simulate_trajectory(self, x0: np.ndarray, xdot0: np.ndarray,
                             dt: float = 0.001) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate ball trajectory with spring-like dynamics toward center.
        
        Implements Eq. from paper: x(t) = x0 cos(ωt) + (v0/ω) sin(ωt)
        
        Args:
            x0: Initial position (2,)
            xdot0: Initial velocity (2,)
            dt: Simulation time step
            
        Returns:
            Tuple of (time_points, positions):
                - time_points: np.ndarray of simulation times
                - positions: np.ndarray of (x, y) positions
        """
        # Determine simulation duration (enough to reach skittle area)
        max_time = 2.0  # seconds - should be sufficient for ball motion
        num_steps = int(max_time / dt)
        
        # Initialize arrays
        time_points = np.linspace(0, max_time, num_steps)
        positions = np.zeros((num_steps, 2))
        
        # Simulate using analytical solution
        # From paper Eq. for trajectory:
        # x(t) = x0 cos(ωt) + (v0/ω) sin(ωt)
        for i, t in enumerate(time_points):
            cos_wt = np.cos(self.omega * t)
            sin_wt = np.sin(self.omega * t)
            
            positions[i] = (
                x0 * cos_wt +
                (xdot0 / self.omega) * sin_wt
            )
            
            # Terminate if ball passes skittle vertically
            if (positions[i][1] > self.skittle_y or 
                np.linalg.norm(positions[i] - np.array([0, self.skittle_y])) < 0.01):
                time_points = time_points[:i+1]
                positions = positions[:i+1]
                break
        
        return time_points, positions
    
    def _compute_min_distance(self, positions: np.ndarray) -> float:
        """
        Compute minimum distance from trajectory to skittle center.
        
        From paper: R(v, φ) = -min_t ||ball(t) - skittle||
        This serves as the reward signal (negative minimum distance)
        
        Args:
            positions: np.ndarray of position points during trajectory
            
        Returns:
            float: negative minimum distance to skittle center
        """
        skittle_pos = np.array([self.skittle_x, self.skittle_y])
        distances = np.linalg.norm(positions - skittle_pos, axis=1)
        min_distance = float(np.min(distances))
        
        return min_distance
    
    def compute_reward(self, velocity: float, angle: float,
                       dt: float = 0.001) -> float:
        """
        Compute reward for a single trial based on trajectory.
        
        Reward is the negative minimum distance between ball trajectory
        and skittle center. This continuous reward is used instead of
        binary success/failure feedback as noted in Discussion section.
        
        Args:
            velocity: float - launch velocity
            angle: float - launch angle in radians
            dt: float - time step for simulation
            
        Returns:
            float: negative minimum distance to skittle center
        """
        min_distance = self.step(velocity, angle, dt=dt)
        reward = -min_distance  # Negative distance = reward
        
        logger.debug(f"Reward computed: {reward:.6f}")
        return reward
    
    def get_trajectory(self) -> Optional[Trajectory]:
        """
        Return the most recent simulated trajectory.
        
        Returns:
            Trajectory: Most recent trajectory from last step() call,
                       or None if no trajectory has been simulated yet
        """
        return self._last_trajectory
    
    def reset(self) -> None:
        """
        Reset simulation state.
        
        Clears stored trajectory data for fresh simulation on next trial.
        """
        self._last_trajectory = None
        logger.debug("SkittlesSimulation reset")
    
    def get_initial_action_mean(self) -> Tuple[float, float]:
        """
        Get initial policy mean in normalized coordinates.
        
        From paper section: normalized coordinates where v_0 is initial 
        mean release velocity, φ_0 is initial mean release angle,
        and σ_0 is initial standard deviation per dimension.
        
        Returns:
            Tuple[float, float]: Initial normalized mean policy (v, φ)
        """
        # From paper: initial normalized policy mean = (0, 0)
        return (0.0, 0.0)
    
    def get_action_variance(self) -> Tuple[float, float]:
        """
        Get initial action variance for normalized coordinates.
        
        From paper: initial covariance matrix Σ_0 = I (identity)
        
        Returns:
            Tuple[float, float]: Initial normalized variance per dimension
        """
        # From paper: initial normalized covariance = identity
        return (1.0, 1.0)

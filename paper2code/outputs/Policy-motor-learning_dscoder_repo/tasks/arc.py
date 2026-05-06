## tasks/arc.py
import numpy as np
import torch
from typing import Dict, Tuple, Optional, List
from scipy.linalg import solve_discrete_are
from scipy.interpolate import interp1d
import logging
import yaml
from pathlib import Path

# Configure module logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ArcSimulation:
    """
    Arc Task Simulation Class
    
    Implements the precision execution task for motor skill learning from the paper.
    Participants guide a cursor through a narrow arc-shaped path using wrist movements.
    Initial behavior is highly variable; improvement comes from reduced variability and
    better trajectory following through practice-based learning.
    
    Based on paper section "Applica7on to a precision motor execu7on task" and config.yaml:
    - config.yaml tasks.arc.movement_model
    - config.yaml tasks.arc.physics_params
    - config.yaml tasks.arc.reward_weights
    - config.yaml training.trials.arc
    """

    def __init__(self, task_params: Optional[Dict] = None,
                 config: Optional[Dict] = None) -> None:
        """
        Initialize the Arc task simulation.
        
        Extracts parameters from config.yaml or task_params dictionary.
        Implements optimal feedback control model for submovements and
        reward computation for arc following and trajectory smoothness.
        
        Args:
            task_params: Dictionary of task parameters (optional, uses config defaults)
            config: Configuration dictionary (optional, uses config.yaml defaults)
        """
        # Extract parameters with type safety and defaults from config.yaml
        self.submovements = int(self._get_param(task_params, 'submovements', 6))
        self.submovement_duration = float(self._get_param(task_params, 'submovement_duration', 130.0)) / 1000  # Convert to seconds
        self.total_duration = float(self._get_param(task_params, 'total_duration', 780.0)) / 1000
        self.control_horizon = float(self._get_param(task_params, 'control_horizon', 280.0)) / 1000
        
        self.inertia = float(self._get_param(task_params, 'inertia', 1.0))
        self.viscosity = float(self._get_param(task_params, 'viscosity', 0.5))
        self.arc_penalty_weight = float(self._get_param(task_params, 'arc_penalty', 1.0))
        self.jerk_penalty_weight = float(self._get_param(task_params, 'jerk_penalty', 1.0))
        
        # Movement parameters - arc channel specifications
        self.arc_radius = 0.1  # meters - radius of channel center
        self.channel_width = 0.02  # meters - half-width of channel
        self.n_points = 100  # Resolution for trajectory evaluation
        
        # Compute number of substeps per submovement
        self.substeps_per_submovement = int(self.control_horizon / 0.001)  # dt=0.001 as per paper
        self.dt = 0.001
        
        # Optimal feedback control parameters (from paper: Guigon 2008 model)
        # State dynamics: x_dot = Ax + Bu
        # For 2D wrist movement with muscle states
        self._build_control_matrices()
        
        # Initial policy configuration - equally-spaced goals along arc
        self.initial_mean = self._initialize_mean()
        self.initial_covariance = 0.01  # Equal variance initial covariance
        
        logger.info(
            f"ArcSimulation initialized: "
            f"submovements={self.submovements}, duration={self.total_duration}s, "
            f"inertia={self.inertia}, viscosity={self.viscosity}"
        )

    def _get_param(self, task_params: Optional[Dict],
                   key: str, default) -> any:
        """Helper to safely get parameter from dict with type conversion."""
        if task_params is None:
            return default
        return task_params.get(key, default)

    def _build_control_matrices(self) -> None:
        """
        Build optimal feedback control matrices from physical parameters.
        
        Implements system dynamics for wrist movement with muscle activation:
        x = [position, velocity, muscle1, muscle2] for one dimension
        
        A: State transition matrix
        B: Input matrix
        Q: State cost matrix (terminal penalty)
        R: Control cost weight
        """
        # State dynamics matrix (1D, then extended to 2D)
        self.A = np.array([
            [0, 1, 0, 0],
            [0, -self.viscosity / self.inertia, self.inertia, self.inertia],
            [0, 0, 0, 1],
            [0, 0, 0, -1 / self.inertia]
        ], dtype=np.float64)
        
        # Input matrix for control
        self.B = np.array([[0, 0, 1, 0]], dtype=np.float64).T
        
        # Terminal cost matrix Q (position and velocity penalties at endpoint)
        self.Q = np.diag([10.0, 10.0, 0.0, 0.0])  # Position and velocity penalties
        
        # Control cost weight
        self.R = 0.01
        
        # Discretize using delta-epsilon method for discrete Riccati
        self.A_disc = np.eye(self.A.shape[0]) + self.A * self.dt
        self.B_disc = self.B * self.dt

    def _initialize_mean(self) -> np.ndarray:
        """
        Initialize goal positions along arc center.
        
        From paper: initial policy mean is equally-spaced points along arc center.
        Creates 6 goals (submovements) along a semi-circular arc.
        
        Returns:
            np.ndarray: Initial mean goals (submovements, 2)
        """
        # Create semi-circular arc from -90 to 0 degrees
        angles = np.linspace(-np.pi/2, 0, self.submovements + 1)
        goal_positions = np.zeros((self.submovements, 2))
        
        for i in range(self.submovements):
            angle = angles[i]
            goal_positions[i] = [
                self.arc_radius * np.cos(angle),
                self.arc_radius * np.sin(angle)
            ]
        
        return goal_positions

    def generate_trajectory(self, subgoals: np.ndarray) -> np.ndarray:
        """
        Generate movement trajectory given subgoal sequence.
        
        Simulates optimal feedback control with intermitently-updated goals.
        Each of the 6 submovements pursues a fixed spatial goal.
        
        Args:
            subgoals: np.ndarray of shape (6, 2) - goal positions for each submovement
            
        Returns:
            np.ndarray: Complete trajectory (n_points, 2)
        """
        trajectory = []
        x_current = np.array([0, 0, 0, 0])  # Initial state (position 0, vel 0, muscles 0)
        
        # Compute optimal control gains for each horizon step
        P = solve_discrete_are(self.A_disc.T, self.B_disc.T, self.Q, self.R)
        L = np.linalg.inv(self.B_disc.T @ P @ self.B_disc + self.R) @ (self.B_disc.T @ P @ self.A_disc)
        
        # Generate complete trajectory by iterating through submovements
        n_total_steps = int(self.total_duration / self.dt)
        step_count = 0
        
        for submov in range(self.submovements):
            if submov >= subgoals.shape[0]:
                break
                
            g_i = subgoals[submov]  # Current subgoal
            n_steps = min(n_total_steps - step_count, self.substeps_per_submovement)
            
            for step in range(n_steps):
                # Add goal contribution to state
                x_full = np.concatenate([[g_i[0], g_i[1]], [g_i[0], g_i[1]]])
                x_current = x_full
                
                # Compute optimal feedback control
                u = -L @ (x_current - np.array([g_i[0], g_i[1], g_i[0], g_i[1]]))
                
                # Simulate dynamics: x_next = A x + B u
                x_next = self.A_disc @ x_current + self.B_disc @ u[0]
                
                # Update state
                x_current = x_next
                
                # Compute cursor position (first two components of state)
                pos = np.array([x_current[0], x_current[1]])
                trajectory.append(pos)
                
                step_count += 1
                if step_count >= n_total_steps:
                    break
        
        return np.array(trajectory)

    def _compute_arc_penalty(self, trajectory: np.ndarray) -> float:
        """
        Compute penalty for deviating from center arc.
        
        Penalty applies if trajectory points fall outside channel boundaries.
        Channel: semi-circle with radius arc_radius ± channel_width
        
        Args:
            trajectory: np.ndarray of positions (n_points, 2)
            
        Returns:
            float: arc penalty (negative distance from center when valid)
        """
        arc_penalty = 0.0
        
        for pos in trajectory:
            dist_from_center = np.linalg.norm(pos)
            # Check if within channel bounds
            if dist_from_center < self.arc_radius - self.channel_width or \
               dist_from_center > self.arc_radius + self.channel_width:
                penalty = abs(dist_from_center - self.arc_radius)
                arc_penalty += penalty
        
        return -arc_penalty

    def _compute_jerk_penalty(self, trajectory: np.ndarray) -> float:
        """
        Compute penalty for non-smooth (jerky) movements.
        
        Based on jerk minimization: integral of squared acceleration.
        Approximates acceleration as second differences in position.
        
        Args:
            trajectory: np.ndarray of positions (n_points, 2)
            
        Returns:
            float: jerk penalty (negative sum of squared accelerations)
        """
        jerk_penalty = 0.0
        
        # Compute acceleration as second differences
        accel = np.diff(trajectory, axis=0, append=trajectory[-1:])
        accel = np.diff(accel, axis=0, append=accel[-1:])
        
        # Sum squared accelerations (proxy for jerk)
        jerk_penalty = np.sum(accel ** 2)
        
        return -jerk_penalty

    def _compute_endpoint_penalty(self, trajectory: np.ndarray) -> float:
        """
        Compute endpoint penalty based on terminal cost.
        
        Final state position and velocity compared to target.
        Terminal cost from optimal control problem (Q matrix).
        
        Args:
            trajectory: np.ndarray of positions (n_points, 2)
            
        Returns:
            float: endpoint penalty
        """
        final_state = np.array([
            trajectory[-1][0], trajectory[-1][1],  # Final position
            np.mean(np.diff(trajectory, axis=0)[-10:]),  # Avg final velocity
            0  # Muscle state (approximation)
        ])
        
        # Terminal cost: j = -x^T Q x
        J = -final_state @ self.Q @ final_state
        
        return float(J)

    def compute_reward(self, subgoals: np.ndarray) -> float:
        """
        Compute combined reward for a trial.
        
        Reward function from paper's Equation 4.1:
        r = w_arc * r_arc + w_jerk * r_jerk + r_endpoint
        
        Args:
            subgoals: np.ndarray of shape (6, 2) - goal positions
            
        Returns:
            float: total reward for the trial (negative value)
        """
        # Generate trajectory from subgoals
        trajectory = self.generate_trajectory(subgoals)
        
        # Compute individual reward components
        arc_reward = self._compute_arc_penalty(trajectory)
        jerk_reward = self._compute_jerk_penalty(trajectory)
        endpoint_reward = self._compute_endpoint_penalty(trajectory)
        
        # Combine with weights from config.yaml
        reward = (
            self.arc_penalty_weight * arc_reward +
            self.jerk_penalty_weight * jerk_reward +
            endpoint_reward
        )
        
        logger.debug(f"Reward computed: arc={arc_reward:.4f}, jerk={jerk_reward:.4f}, "
                     f"endpoint={endpoint_reward:.4f}, total={reward:.4f}")
        
        return reward

    def step(self, subgoals: np.ndarray) -> float:
        """
        Execute single trial and return reward.
        
        Wrapper for compute_reward that logs trial info.
        
        Args:
            subgoals: np.ndarray of shape (6, 2) - goal positions
            
        Returns:
            float: trial reward
        """
        return self.compute_reward(subgoals)

    def evaluate_success(self, subgoals: np.ndarray) -> bool:
        """
        Evaluate whether trial stays within channel.
        
        For arc task: movement must stay within channel-width boundary from arc center
        
        Args:
            subgoals: np.ndarray of shape (6, 2) - goal positions
            
        Returns:
            bool: True if successfully within channel throughout trajectory
        """
        trajectory = self.generate_trajectory(subgoals)
        
        for pos in trajectory:
            dist_from_center = np.linalg.norm(pos)
            if dist_from_center < self.arc_radius - self.channel_width or \
               dist_from_center > self.arc_radius + self.channel_width:
                return False
        
        return True

    def reset(self) -> None:
        """
        Reset simulation state.
        
        Clears any cached trajectories or states between trials.
        """
        logger.debug("ArcSimulation reset")

    def get_initial_policy_parameters(self) -> Dict[str, np.ndarray]:
        """
        Get initial policy parameters for matching human performance.
        
        Returns:
            Dict[str, np.ndarray]:
                - 'mean': Initial mean subgoals (6, 2)
                - 'variance': Initial log-covariance (scalar)
        """
        return {
            'mean': self.initial_mean.copy(),
            'variance': np.log(self.initial_covariance)
        }

    def analyze_block(self, subgoals_list: List[np.ndarray]) -> Dict[str, float]:
        """
        Analyze batch of trials (block) for performance metrics.
        
        From paper: Analysis over blocks of 120 trials per config.yaml
        
        Args:
            subgoals_list: List of np.ndarray of shape (6, 2) - goal sequences
            
        Returns:
            Dict[str, float]:
                - success_rate: Fraction of successful trials
                - mean_error: Average deviation from channel
        """
        successes = sum(1 for subgoals in subgoals_list if self.evaluate_success(subgoals))
        total = len(subgoals_list)
        
        # Collect all trajectory distances
        all_distances = []
        for subgoals in subgoals_list:
            trajectory = self.generate_trajectory(subgoals)
            distances = np.linalg.norm(trajectory, axis=1)
            all_distances.extend(distances.flatten())
        
        mean_deviation = np.abs(np.mean(np.array(all_distances)) - self.arc_radius)
        
        return {
            'success_rate': successes / total if total > 0 else 0.0,
            'mean_deviation': mean_deviation
        }

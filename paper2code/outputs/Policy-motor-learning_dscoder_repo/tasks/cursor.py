## tasks/cursor.py
import numpy as np
import torch
from typing import Dict, Tuple, Optional, List
from scipy.special import i0
from scipy.linalg import solve
import logging

# Configure module logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CursorSimulation:
    """
    Cursor Control Task Simulation Class
    
    Implements the "de novo" bimanual cursor control learning task from the paper.
    Participants must learn a controller to move a cursor using their left and right hands
    through a non-intuitive mapping to target a moving cursor.
    
    Key components:
    - Action space: 4 dimensions [left_hand_x, left_hand_y, right_hand_x, right_hand_y]
    - State: target angle (0-2π radians)
    - Policy: State-dependent Gaussian using von Mises basis functions
    - Reward: Negative Euclidean distance between cursor and target
    
    Based on paper section "Applica7on to a "de novo" cursor control task" and config.yaml:
    - config.yaml tasks.cursor.basis_functions
    - config.yaml tasks.cursor.initial_policy
    - config.yaml training.learning_rates.cursor_mean/var
    """

    def __init__(self, task_params: Optional[Dict] = None,
                 config: Optional[Dict] = None) -> None:
        """
        Initialize the Cursor control task simulation.
        
        Extracts parameters from config.yaml or task_params dictionary.
        Implements basis function computation and initial policy estimation.
        
        Args:
            task_params: Dictionary of task parameters (optional, uses config defaults)
            config: Configuration dictionary (optional, uses config.yaml defaults)
        """
        # Extract task parameters from config or dict with defaults
        self.action_dim = int(self._get_param(task_params, 'action_dim', 4))
        self.n_basis = int(self._get_param(task_params, 'n_basis', 31))
        self.kappa = float(self._get_param(task_params, 'kappa', 5.0))
        self.target_distance = float(self._get_param(task_params, 'target_distance', 0.12))
        self.ridge_alpha = float(self._get_param(task_params, 'ridge_alpha', 1.0))
        self.n_init_trials = int(self._get_param(task_params, 'n_init_trials', 120))

        # Set seed for reproducibility in initial policy estimation
        np.random.seed(42)

        # Initialize basis function centers (equally spaced around circle)
        self.centers = np.linspace(0, 2 * np.pi, self.n_basis, endpoint=False)
        self.basis_output = np.zeros(self.n_basis)

        # Initialize policy weights (4D action space)
        self.weights = np.zeros((self.n_basis, self.action_dim))

        # Initialize log-variance for covariance (shared across dimensions)
        self.log_var = np.log(0.1)

        # Value function for state-dependent baseline tracking
        self.value_function_weights = np.zeros(self.n_basis)

        logger.info(
            f"CursorSimulation initialized: "
            f"action_dim={self.action_dim}, basis_count={self.n_basis}, "
            f"kappa={self.kappa}, target_distance={self.target_distance}m"
        )

    def _get_param(self, task_params: Optional[Dict], 
                   key: str, default) -> any:
        """Helper to safely get parameter from dict with type conversion."""
        if task_params is None:
            return default
        return task_params.get(key, default)

    def compute_basis_functions(self, state: float) -> np.ndarray:
        """
        Compute von Mises basis function values for current state.
        
        Implements basis function φ_i(s) = exp[κ cos(s - c_i)] / (2π I₀(κ))
        where s is target angle (state), c_i are basis function centers.
        
        Args:
            state: float - Target angle in radians
            
        Returns:
            np.ndarray: Vector of basis function values (shape: n_basis,)
        """
        state = float(state)
        self.basis_output = np.zeros(self.n_basis)
        
        for i in range(self.n_basis):
            center = self.centers[i]
            kernel = np.exp(self.kappa * np.cos(state - center))
            normalization = 2 * np.pi * i0(self.kappa)
            self.basis_output[i] = kernel / normalization
        
        return self.basis_output

    def compute_initial_policy(self) -> Dict[str, np.ndarray]:
        """
        Estimate initial policy weights to match human-like early performance.
        
        Simulates initial behavior and fits basis function weights via ridge regression.
        Uses residual variance to initialize covariance parameters.
        
        Returns:
            Dict[str, np.ndarray]: Dictionary with:
                - 'weights': (n_basis x action_dim) fitted policy weights
                - 'value_func': (n_basis,) fitted value function weights
                - 'variance': log-variance for covariance initialization
        """
        logger.info("Estimating initial policy weights from simulated trials")
        
        # Generate synthetic initial behavior
        X_train = np.zeros((self.n_init_trials, self.n_basis))
        y_train = np.zeros((self.n_init_trials, self.action_dim))
        rewards = []

        for i in range(self.n_init_trials):
            # Random target angle
            state = np.random.uniform(0, 2 * np.pi)
            X_train[i] = self.compute_basis_functions(state)

            # Simulate initial behavior with small bias toward target
            target_x = self.target_distance * np.cos(state)
            target_y = self.target_distance * np.sin(state)
            
            # Generate actions with some error to mimic imperfect early performance
            noise_scale = 0.05
            action = np.array([
                target_x + np.random.randn() * noise_scale,
                target_y + np.random.randn() * noise_scale,
                target_x + np.random.randn() * noise_scale,
                target_y + np.random.randn() * noise_scale
            ])
            y_train[i] = action

            # Compute reward (negative distance)
            cursor_pos = action[:2] + action[2:]
            reward = -np.linalg.norm(cursor_pos - np.array([target_x, target_y]))
            rewards.append(reward)

        # Fit ridge regression for each action component
        for j in range(self.action_dim):
            X = X_train
            y = y_train[:, j]
            # Ridge regression: (X'X + αI)w = X'y
            A = X.T @ X + self.ridge_alpha * np.eye(self.n_basis)
            b = X.T @ y
            self.weights[:, j] = solve(A, b)

        # Fit value function weights using averaged rewards
        y_rewards = np.array(rewards)
        A = X_train.T @ X_train + self.ridge_alpha * np.eye(self.n_basis)
        b = X_train.T @ y_rewards
        self.value_function_weights = solve(A, b)

        # Initialize log-variance from residual error
        predictions = X_train @ self.weights
        residuals = y_train - predictions
        var_estimate = np.var(residuals)
        self.log_var = np.log(np.maximum(var_estimate, 0.01))

        logger.info(f"Initial policy estimated: weights shape {self.weights.shape}, "
                   f"log_var={self.log_var:.2f}")

        return {
            'weights': self.weights,
            'value_func': self.value_function_weights,
            'variance': self.log_var
        }

    def compute_reward(self, action: torch.Tensor, target_angle: float) -> float:
        """
        Compute reward for current trial based on cursor-target distance.
        
        Reward is negative Euclidean distance between cursor position and target.
        Cursor position derived from 4D action space as (a_Lx+a_Ly, a_Rx+a_Ry).
        Target position computed from target angle and distance.
        
        Args:
            action: torch.Tensor - 4D action vector [a_Lx, a_Ly, a_Rx, a_Ry]
            target_angle: float - Target angle in radians
            
        Returns:
            float: Negative Euclidean distance to target (reward)
        """
        action_np = action.float().numpy()
        
        # Compute cursor position from actions
        # Cursor x = a_Lx + a_Ly, Cursor y = a_Rx + a_Ry
        cursor_x = action_np[0] + action_np[1]
        cursor_y = action_np[2] + action_np[3]
        
        # Compute target position from angle
        target_x = self.target_distance * np.cos(target_angle)
        target_y = self.target_distance * np.sin(target_angle)
        
        # Compute Euclidean distance
        distance = np.linalg.norm([cursor_x - target_x, cursor_y - target_y])
        reward = -distance  # Negative distance = reward
        
        return float(reward)

    def step(self, action: torch.Tensor, target_angle: float) -> float:
        """
        Execute a single trial step and return reward.
        
        Args:
            action: torch.Tensor - 4D action vector [a_Lx, a_Ly, a_Rx, a_Ry]
            target_angle: float - Target angle in radians
            
        Returns:
            float: Reward for current trial
        """
        reward = self.compute_reward(action, target_angle)
        return reward

    def get_initial_policy_state(self) -> Dict[str, torch.Tensor]:
        """
        Get initial policy state tensors matching human early performance.
        
        Returns:
            Dict[str, torch.Tensor]: Initial policy parameters:
                - 'weights': Basis function weights (n_basis x action_dim)
                - 'value_func': Value function weights (n_basis,)
                - 'log_var': Log-variance for covariance initialization
        """
        return {
            'weights': torch.tensor(self.weights, dtype=torch.float32),
            'value_func': torch.tensor(self.value_function_weights, dtype=torch.float32),
            'log_var': torch.tensor([self.log_var], dtype=torch.float32) * torch.ones(
                self.action_dim, dtype=torch.float32
            )
        }

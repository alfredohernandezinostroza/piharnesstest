"""
Gaussian Policy implementation for policy-gradient learning.

This module implements the core policy gradient algorithm from the paper,
providing a fully parameterized Gaussian policy that learns both mean
and variance parameters through trial-by-trial updates.

Core Theory:
============
The policy follows a multivariate Gaussian distribution:
    π(a|s) ~ N(μ, Σ)

Where:
- μ (mean): Central tendency of actions (learnable)
- Σ (covariance): Action uncertainty (learned via log-variance)

Update Rules (from paper Eq. 2 & 5):
====================================
Mean update:
    μ_{i+1} = μ_i + α · (R(a_i) - R̄_i) · Σ^{-1}(a_i - μ_i)

Variance update (log-eigenvalues):
    log(Σ²)_{i+1} = log(Σ²)_i + α · (R(a_i) - R̄_i) · ½[(a_i - μ_i)²/σ² - 1]

RPE Baseline:
=============
Running estimate of recent rewards to reduce gradient variance:
    R̄_{i+1} = (1 - β)R̄_i + β · R(a_i)
where β = 0.95
"""

from __future__ import annotations

import numpy as np
import torch
from typing import Optional, Tuple, Dict, Any

from ..utils.typing import PolicyState, Action


class GaussianPolicy:
    """
    Parameterized Gaussian policy for continuous action spaces.
    
    Implements a fully differentiable Gaussian policy with learnable
    mean and covariance parameters. Supports both diagonal covariance
    (action-independent variances) and rotating covariance (for 2D tasks).
    
    The policy uses log-variance parameterization for numerical stability,
    ensuring that variances remain strictly positive throughout learning.
    
    Attributes:
        action_dim: Dimensionality of action space.
        mean: Policy mean vector, shape (action_dim,).
        log_var: Log-variance parameters, shape (action_dim,).
        rotation: Rotation angle for 2D covariance (skittles-specific).
        learning_rate_mean: Learning rate for mean updates.
        learning_rate_var: Learning rate for variance updates.
        use_ppo_constraint: Whether to apply PPO-style gradient clipping.
        
    Example:
        >>> policy = GaussianPolicy(action_dim=2, init_variance=1.0)
        >>> action, log_prob = policy.sample(np.array([0.0, 0.0]))  # state-dependent
        >>> new_state = policy.update(mean_gradient, var_gradient, reward)
    """
    
    def __init__(
        self,
        action_dim: int,
        init_mean: Optional[np.ndarray] = None,
        init_variance: float = 1.0,
        init_covariance_rotation: Optional[float] = None,
        learning_rate_mean: float = 0.1,
        learning_rate_var: float = 0.1,
        use_ppo_constraint: bool = True,
        ppo_epsilon: float = 0.1,
    ):
        """
        Initialize Gaussian policy with specified parameters.
        
        Args:
            action_dim: Dimensionality of action space.
            init_mean: Initial mean values. If None, starts at zeros.
            init_variance: Initial variance (standard deviation).
                           Used to set initial log-variance.
            init_covariance_rotation: Rotation angle for 2D covariance (0 to 2π).
            learning_rate_mean: Learning rate μ updates.
            learning_rate_var: Learning rate for log-variance updates.
            use_ppo_constraint: Apply PPO-style constraints to prevent divergence.
            ppo_epsilon: PPO constraint bound parameter.
            
        Note:
            For 2D tasks (like skittles), the rotation parameter is included
            as a third parameter to allow the policy covariance to align with
            the reward landscape shape.
        """
        self.action_dim = action_dim
        self.use_ppo_constraint = use_ppo_constraint
        self.ppo_epsilon = ppo_epsilon
        self.learning_rate_mean = learning_rate_mean
        self.learning_rate_var = learning_rate_var
        
        # Initialize mean
        if init_mean is None:
            self._mean = np.zeros(action_dim)
        else:
            self._mean = np.array(init_mean, dtype=np.float64)
        
        # Initialize variance from std
        init_log_var = 2 * np.log(np.full(action_dim, init_variance))
        self._log_var = np.asarray(init_log_var, dtype=np.float64)
        
        # Initialize rotation (for 2D tasks)
        self._rotation = init_covariance_rotation
        
        # Validate dimensions
        if self.action_dim != len(self._mean):
            raise ValueError(
                f"Action dimension {action_dim} does not match mean length {len(self._mean)}"
            )
        
        if self.action_dim != len(self._log_var):
            raise ValueError(
                f"Action dimension {action_dim} does not match log_var length {len(self._log_var)}"
            )
        
        # Ensure rotation is valid for 2D
        if self.action_dim != 2 and init_covariance_rotation is not None:
            raise ValueError(
                f"Covariance rotation only supported for 2D action spaces, got {action_dim}"
            )
    
    @property
    def mean(self) -> np.ndarray:
        """Policy mean vector."""
        return self._mean.copy()
    
    @mean.setter
    def mean(self, value: np.ndarray) -> None:
        """Set policy mean after validation."""
        self._mean = np.asarray(value, dtype=np.float64).reshape(-1)
    
    @property
    def log_var(self) -> np.ndarray:
        """Log-variance parameters."""
        return self._log_var.copy()
    
    @log_var.setter
    def log_var(self, value: np.ndarray) -> None:
        """Set log-variance after validation."""
        self._log_var = np.asarray(value, dtype=np.float64).reshape(-1)
    
    @property
    def var(self) -> np.ndarray:
        """Variance values (exponentiated log-variance)."""
        return np.exp(self._log_var)
    
    @property
    def std(self) -> np.ndarray:
        """Standard deviation values."""
        return np.exp(self._log_var / 2.0)
    
    @property
    def rotation(self) -> Optional[float]:
        """Rotation angle for 2D covariance (skittles)."""
        return self._rotation
    
    @rotation.setter
    def rotation(self, value: Optional[float]) -> None:
        """Set rotation angle."""
        self._rotation = value
    
    @property
    def n_params(self) -> int:
        """Total number of learnable parameters."""
        base_params = self.action_dim
        log_var_params = self.action_dim
        rotation_param = 1 if self._rotation is not None else 0
        return base_params + log_var_params + rotation_param
    
    def _get_covariance_matrix(self) -> np.ndarray:
        """
        Compute covariance matrix from log-variance and rotation parameters.
        
        For 2D, this applies rotation to align with reward landscape.
        For higher dimensions, returns diagonal covariance.
        """
        dim = self.action_dim
        diag = np.diag(np.exp(self._log_var))
        
        if dim == 2 and self._rotation is not None:
            # Rotated 2D covariance
            cos_r = np.cos(self._rotation)
            sin_r = np.sin(self._rotation)
            Q_rot = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
            cov = Q_rot @ diag @ Q_rot.T
            return cov
        
        return diag
    
    def _get_log_covariance(self) -> np.ndarray:
        """
        Log-covariance for gradient computations.
        
        Returns log-variance for diagonal case, or appropriate gradient
        terms for rotated 2D case.
        """
        return self._log_var.copy()
    
    def get_state(self) -> PolicyState:
        """
        Get current policy state as PolicyState object.
        
        Returns:
            PolicyState containing mean, log_var, and rotation.
        """
        return PolicyState(
            mean=self._mean.copy(),
            log_var=self._log_var.copy(),
            rotation=self._rotation if self.action_dim == 2 else None
        )
    
    def set_state(self, state: PolicyState) -> None:
        """
        Set policy state from PolicyState object.
        
        Args:
            state: PolicyState to copy from.
        """
        self._mean = state.mean.copy()
        self._log_var = state.log_var.copy()
        self._rotation = state.rotation
    
    def sample(self, 
               state: Optional[np.ndarray] = None,
               n_samples: int = 1) -> Tuple[np.ndarray, torch.Tensor]:
        """
        Sample action(s) from the policy distribution.
        
        Args:
            state: Task state (for state-dependent policies).
                   For this basic policy, this is ignored.
            n_samples: Number of samples to draw.
            
        Returns:
            Tuple of:
                - actions: Sampled actions, shape (n_samples, action_dim).
                - log_probs: Log probabilities of sampled actions, shape (n_samples,).
        """
        cov = self._get_covariance_matrix()
        
        # Sample from multivariate Gaussian
        if n_samples == 1:
            action = np.random.multivariate_normal(self._mean, cov)
            actions = action.reshape(1, -1)
        else:
            actions = np.random.multivariate_normal(
                self._mean, cov, size=n_samples
            )
        
        # Compute log probabilities
        diff = actions - self._mean  # (n_samples, action_dim)
        
        if not self._requires_rotation:
            # Diagonal covariance (or high-dimensional)
            inv_cov = np.diag(1.0 / self.var)
            exponent = -0.5 * (diff @ inv_cov * diff).sum(axis=1)
            log_prob_prefactor = -0.5 * (
                self.action_dim * np.log(2 * np.pi) + self._log_var.sum()
            )
            log_probs = log_prob_prefactor + exponent
        else:
            # Rotated covariance for 2D
            cos_r = np.cos(self._rotation)
            sin_r = np.sin(self._rotation)
            Q = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
            Q_T = Q.T
            
            # Transformed difference
            diff_T = diff @ Q
            exponent = -0.5 * np.sum(np.square(diff_T) / self.var, axis=1)
            log_prob_prefactor = -0.5 * (
                self.action_dim * np.log(2 * np.pi) + self._log_var.sum()
            )
            log_probs = log_prob_prefactor + exponent
        
        return actions, log_probs
    
    def compute_gradient_mean(self,
                              action: np.ndarray,
                              log_prob: float,
                              reward: float,
                              baseline: float,
                              state: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute gradient of log-policy w.r.t. mean parameters.
        
        Implements ∇_μ log π(a|μ, Σ) = Σ^{-1}(a - μ)
        
        Args:
            action: Sampled action, shape (action_dim,).
            log_prob: Log probability of the sampled action.
            reward: Reward obtained from the action.
            baseline: Running estimate of average reward (R̄).
            state: Current state (optional, for state-dependent policies).
            
        Returns:
            Gradient vector, shape (action_dim,).
        """
        reward_prediction_error = reward - baseline
        
        cov = self._get_covariance_matrix()
        inv_cov = np.linalg.inv(cov)
        
        # ∇_μ log π = Σ^{-1}(a - μ)
        gradient = inv_cov @ (action - self._mean) * reward_prediction_error
        
        return gradient
    
    def compute_gradient_variance(self,
                                  action: np.ndarray,
                                  log_prob: float,
                                  reward: float,
                                  baseline: float) -> np.ndarray:
        """
        Compute gradient of log-policy w.r.t. log-variance parameters.
        
        Implements ∇_log_var log π = ½[(a - μ)²/σ² - 1]
        
        Args:
            action: Sampled action, shape (action_dim,).
            log_prob: Log probability of the sampled action.
            reward: Reward obtained.
            baseline: Running estimate of average reward (R̄).
            
        Returns:
            Gradient for log-variance parameters, shape (action_dim,).
        """
        reward_prediction_error = reward - baseline
        
        # Gradient of log π w.r.t. log σ²:
        # ∇_log_var log π = ½[ (a - μ)²/σ² - 1]
        diff_sq = (action - self._mean) ** 2
        gradient = 0.5 * (diff_sq / self.var - 1.0) * reward_prediction_error
        
        return gradient
    
    def compute_gradient_rotation(self,
                                  action: np.ndarray,
                                  log_prob: float,
                                  reward: float,
                                  baseline: float) -> float:
        """
        Compute gradient w.r.t. rotation angle (2D covariance rotation).
        
        Implements the rotation gradient derived from policy:
        ∇_θ log π = trace(Q^T z z^T Λ^{-1} Q Q_rot)
        
        Only defined for 2D tasks with rotated covariance.
        
        Args:
            action: Sampled action, shape (2,).
            log_prob: Log probability of the action.
            reward: Reward obtained.
            baseline: Running estimate of average reward.
            
        Returns:
            Gradient scalar for rotation angle.
            
        Note:
            See paper Eq. (2) and rotation matrix derivation for details.
        """
        if not self._requires_rotation:
            return 0.0
        
        reward_prediction_error = reward - baseline
        
        # Compute rotation gradient
        # z = a - μ
        z = action - self._mean
        
        # Q rotation matrix and Q_rot derivative
        cos_r = np.cos(self._rotation)
        sin_r = np.sin(self._rotation)
        Q = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
        Q_rot = np.array([[-sin_r, cos_r],
                         [-cos_r, -sin_r]])
        
        # Λ^{-1} = diag(exp(-log_var))
        Lambda_inv = np.diag(np.exp(-self._log_var))
        
        # Trace term
        term = Q.T @ np.outer(z, z) @ Q @ Lambda_inv @ Q_rot
        grad = np.trace(term)
        
        # Scale by RPE
        final_grad = grad * reward_prediction_error
        
        return final_grad
    
    def update_mean(self,
                    gradient: np.ndarray,
                    reward: float,
                    baseline: float) -> np.ndarray:
        """
        Apply mean update with optional PPO-style constraints.
        
        Args:
            gradient: Mean gradient from compute_gradient_mean.
            reward: Reward from the trial.
            baseline: Current baseline estimate.
            
        Returns:
            Updated mean array.
        """
        std = self.std
        
        if self.use_ppo_constraint:
            # PPO-style constraint: |Δμ| ≤ ε · std · sqrt(dim)
            max_update = self.ppo_epsilon * std * np.sqrt(self.action_dim)
            grad_norm = np.linalg.norm(gradient)
            
            if grad_norm > max_update:
                gradient = max_update * gradient / grad_norm
        
        # Apply gradient update
        # μ_{i+1} = μ_i + α · RPE · ∇_μ log π
        RPE = reward - baseline
        updated_mean = self._mean + self.learning_rate_mean * gradient
        
        return updated_mean
    
    def update_variance(self,
                        gradient: np.ndarray,
                        reward: float,
                        baseline: float) -> np.ndarray:
        """
        Apply log-variance update.
        
        Args:
            gradient: Log-variance gradient.
            reward: Reward from the trial.
            baseline: Current baseline estimate.
            
        Returns:
            Updated log-variance array.
        """
        RPE = reward - baseline
        updated_log_var = self._log_var + self.learning_rate_var * gradient
        
        # Clamp to prevent numerical issues
        updated_log_var = np.clip(updated_log_var, -10.0, 10.0)
        
        return updated_log_var
    
    def update_rotation(self,
                        gradient: float,
                        reward: float,
                        baseline: float) -> float:
        """
        Apply rotation update (2D tasks only).
        
        Args:
            gradient: Rotation gradient.
            reward: Reward from the trial.
            baseline: Current baseline estimate.
            
        Returns:
            Updated rotation angle.
        """
        if not self._requires_rotation:
            return self._rotation
        
        RPE = reward - baseline
        updated_rotation = self._rotation + self.learning_rate_mean * gradient * RPE
        
        # Keep rotation in [0, 2π)
        updated_rotation = updated_rotation % (2 * np.pi)
        
        return updated_rotation
    
    def compute_learning_rate(self,
                              mean_grad: np.ndarray,
                              mean_new: np.ndarray) -> float:
        """
        Compute effective learning rate from mean update.
        
        Args:
            mean_grad: Gradient before update.
            mean_new: Mean after update.
            
        Returns:
            Effective learning rate scalar.
        """
        RPE = 0.5  # Estimate (actual depends on reward)
        return float(np.linalg.norm(mean_new - self._mean) / 
                     (RPE * np.linalg.norm(mean_grad) + 1e-8))
    
    @property
    def _requires_rotation(self) -> bool:
        """Check if this policy uses rotation (2D tasks)."""
        return self.action_dim == 2 and self._rotation is not None
    
    def __repr__(self) -> str:
        """String representation."""
        return (f"GaussianPolicy(action_dim={self.action_dim}, "
                f"params={self.n_params})")


def create_policy_from_config(config: dict) -> GaussianPolicy:
    """
    Factory function to create a GaussianPolicy from configuration dict.
    
    Args:
        config: Dictionary containing policy configuration:
            - action_dim: int
            - init_variance: float (default 1.0)
            - init_mean: np.ndarray, optional
            - init_cov_rotation: float, optional
            
    Returns:
        Configured GaussianPolicy instance.
    """
    action_dim = config.get('action_dim', 2)
    init_variance = config.get('init_variance', 1.0)
    init_mean = config.get('init_mean', None)
    init_rotation = config.get('init_covariance_rotation', None)
    
    return GaussianPolicy(
        action_dim=action_dim,
        init_mean=init_mean,
        init_variance=init_variance,
        init_covariance_rotation=init_rotation
    )

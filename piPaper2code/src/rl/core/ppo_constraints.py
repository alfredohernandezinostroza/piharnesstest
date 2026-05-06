"""
PPO-style constraint functions for stable trial-by-trial policy updates.

This module implements gradient clipping constraints that prevent
policy updates from becoming too large in a single trial, which can
cause divergence. The constraints are inspired by PPO (Proximal Policy
Optimization) but adapted for the single-sample setting of motor skill learning.

Key Constraints:
===============

Mean Constraint:
---------------
|Δμ| ≤ ε · std · √dim

Where:
- Δμ: Mean update vector
- ε: PPO epsilon parameter (default 0.1)
- std: Current standard deviation per dimension
- dim: Action dimensionality

Variance Constraint:
-------------------
|Δlog_vars| ≤ δ_max

Where:
- Δlog_var: Log-variance update
- δ_max: Maximum absolute update (default 0.5)

These constraints ensure that learning remains stable even with
large individual reward prediction errors.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Optional


def apply_ppo_constraint_mean(
    gradient: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    epsilon: float = 0.1,
    action_dim: Optional[int] = None,
) -> Tuple[np.ndarray, float]:
    """
    Apply PPO-style constraint on mean gradient update.
    
    Implements: |Δμ| ≤ ε · std · √dim
    
    This prevents individual trials from causing large mean shifts.
    
    Args:
        gradient: Raw mean gradient (before clamping).
        mean: Current policy mean values.
        std: Current standard deviations.
        epsilon: PPO bound parameter (default 0.1).
        action_dim: Action dimension (optional, inferred from std if None).
        
    Returns:
        Tuple of (clamped_gradient, max_update_threshold):
            - clamped_gradient: Gradient after constraint application.
            - max_update_threshold: The per-dimension upper bound.
    """
    action_dim = action_dim or len(standard_deviation)
    
    # Compute maximum allowed update per dimension
    # max_update = epsilon * std * sqrt(dim)
    max_update = epsilon * std * np.sqrt(action_dim)
    
    # Compute gradient magnitude
    grad_norm = np.linalg.norm(gradient)
    
    # Clamp if necessary
    if grad_norm > np.sum(max_update):
        # Scale gradient to respect bound
        clamped_gradient = max_update * (gradient / grad_norm)
    else:
        clamped_gradient = gradient.copy()
    
    return clamped_gradient, max_update
    
    # Alternative: apply per-dimension bound
    # clamped_gradient = np.clip(
    #     gradient,
    #     -max_update,
    #     max_update
    # )
    # return clamped_gradient, max_update


def apply_ppo_constraint_mean_clipped(
    mean: np.ndarray,
    gradient: np.ndarray,
    std: np.ndarray,
    learning_rate: float,
    epsilon: float = 0.1,
) -> np.ndarray:
    """
    Apply PPO constraint and compute updated mean.
    
    This is a convenience function that applies constraints and returns
    the updated mean in one step.
    
    Args:
        mean: Current policy mean.
        gradient: Mean gradient.
        std: Standard deviation vector.
        learning_rate: Learning rate for mean updates.
        epsilon: PPO constraint parameter.
        
    Returns:
        Updated mean array after constrained update.
    """
    action_dim = len(mean)
    max_update = epsilon * std * np.sqrt(action_dim)
    
    # Compute unconstrained update
    update = learning_rate * gradient
    
    # Compute update magnitude
    update_norm = np.linalg.norm(update)
    
    if update_norm > np.sum(max_update):
        # Scale update to respect bound
        update = max_update * (update / update_norm)
    
    # Apply update
    updated_mean = mean + update
    
    return updated_mean


def apply_ppo_constraint_var(
    gradient: np.ndarray,
    log_var: np.ndarray,
    delta_max: float = 0.5,
) -> Tuple[np.ndarray, float]:
    """
    Apply constraint on variance update magnitude.
    
    Prevents the log-variance from being updated too aggressively,
    which could lead to numerical instability or loss of exploration.
    
    Args:
        gradient: Log-variance gradient.
        log_var: Current log-variance values.
        delta_max: Maximum absolute update value (default 0.5).
        
    Returns:
        Tuple of (clamped_gradient, delta_max_applied):
            - clamped_gradient: Gradients with magnitude constraint.
            - delta_max_applied: The constraint threshold used.
    """
    # Compute gradient magnitude
    grad_norm = np.linalg.norm(gradient)
    
    if grad_norm > delta_max:
        # Scale down gradient
        clamped_gradient = delta_max * (gradient / grad_norm)
    else:
        clamped_gradient = gradient.copy()
    
    return clamped_gradient, delta_max


def apply_ppo_constraint_var_absolute(
    gradient: np.ndarray,
    log_var: np.ndarray,
    abs_max: float = 1.0,
) -> np.ndarray:
    """
    Apply absolute bound on log-variance update steps.
    
    Args:
        gradient: Gradient for log-variance.
        log_var: Current log-variance.
        abs_max: Absolute maximum allowed per-step change.
        
    Returns:
        Clamped update step.
    """
    # Clip each dimension to absolute bound
    return np.clip(gradient, -abs_max, abs_max)


def clip_parameter_changes(
    current: np.ndarray,
    previous: np.ndarray,
    max_change: float,
) -> np.ndarray:
    """
    Clip individual parameter changes to prevent large jumps.
    
    Args:
        current: New parameter values after potential large update.
        previous: Previous parameter values.
        max_change: Maximum allowed change per parameter.
        
    Returns:
        Clamped parameter values ensuring no individual parameter
        changes by more than max_change.
    """
    diffs = current - previous
    changes = np.abs(diffs)
    
    # Identify parameters that exceeded max_change
    exceeded = changes > max_change
    
    # Scale down the over-large changes
    if np.any(exceeded):
        # Scale all problematic changes proportionally
        total_exceeded = np.sum(changes[exceeded])
        scale = (max_change * np.sum(exceeded)) / total_exceeded
        diffs[exceeded] = np.sign(diffs[exceeded]) * (
            diffs[exceeded] * scale
        )
    
    return previous + diffs


def compute_adaptive_epsilon(
    reward_variance: float,
    baseline_reward_variance: float,
    current_epsilon: float = 0.1,
    min_epsilon: float = 0.01,
    max_epsilon: float = 0.5,
) -> float:
    """
    Compute adaptive epsilon based on reward prediction error variance.
    
    When RPE variance is high, use more conservative updates (smaller epsilon).
    When RPE variance is low, can afford more aggressive learning.
    
    Args:
        reward_variance: Current reward variance.
        baseline_reward_variance: Variance baseline (running average).
        current_epsilon: Current epsilon value.
        min_epsilon: Minimum allowed epsilon.
        max_epsilon: Maximum allowed epsilon.
        
    Returns:
        Computed epsilon value between min and max.
    """
    # Compute variance ratio
    if baseline_reward_variance > 0:
        variance_ratio = reward_variance / baseline_reward_variance
    else:
        variance_ratio = 1.0
    
    # If variance is very high relative to baseline, reduce epsilon
    if variance_ratio > 3.0:
        new_epsilon = current_epsilon * 0.5
    elif variance_ratio < 0.5:
        new_epsilon = current_epsilon * 1.2
    else:
        new_epsilon = current_epsilon
    
    # Clamp to valid range
    return np.clip(new_epsilon, min_epsilon, max_epsilon)


def safe_divide(a: np.ndarray, 
                b: np.ndarray,
                denominator: float = 1e-8) -> np.ndarray:
    """
    Perform safe division with numerical stability.
    
    Args:
        a: Numerator array.
        b: Denominator array.
        denominator: Small constant to prevent division by zero.
        
    Returns:
        Element-wise a / (b + denominator).
    """
    return a / (b + denominator)


class ConstraintManager:
    """
    Manages PPO-style constraints across multiple parameters.
    
    Provides a unified interface for applying all constraint types
    during a learning step.
    """
    
    def __init__(self,
                 ppo_epsilon: float = 0.1,
                 ppo_delta_max: float = 0.5,
                 min_epsilon: float = 0.01,
                 adaptive_epsilon: bool = False):
        """
        Initialize constraint manager.
        
        Args:
            ppo_epsilon: Mean constraint epsilon.
            ppo_delta_max: Variance constraint delta max.
            min_epsilon: Minimum epsilon for adaptive mode.
            adaptive_epsilon: Whether to adapt epsilon based on RPE variance.
        """
        self.ppo_epsilon = ppo_epsilon
        self.ppo_delta_max = ppo_delta_max
        self.min_epsilon = min_epsilon
        self.adaptive_epsilon = adaptive_epsilon
        
        # Track RPE variance for adaptive mode
        self._rpe_sum = 0.0
        self._rpe_squared_sum = 0.0
        self._n_updates = 0
    
    @property
    def effective_epsilon(self) -> float:
        """Compute effective epsilon (adaptive or constant)."""
        if self.adaptive_epsilon and self._n_updates > 100:
            # Compute current RPE variance
            mean_sq = (self._rpe_sum / self._n_updates) ** 2
            variance = (self._rpe_squared_sum / self._n_updates) - mean_sq
            current_epsilon = compute_adaptive_epsilon(
                variance,
                self._current_baseline_variance,
                self.ppo_epsilon,
                self.min_epsilon
            )
            return current_epsilon
        return self.ppo_epsilon
    
    def apply_mean_constraint(self,
                              gradient: np.ndarray,
                              mean: np.ndarray,
                              std: np.ndarray) -> Tuple[np.ndarray, float]:
        """Apply mean constraint and return (constrained_grad, bound)."""
        return apply_ppo_constraint_mean(
            gradient, mean, std,
            epsilon=self.effective_epsilon
        )
    
    def apply_variance_constraint(self,
                                  gradient: np.ndarray,
                                  log_var: np.ndarray) -> Tuple[np.ndarray, float]:
        """Apply variance constraint and return (constrained_grad, bound)."""
        return apply_ppo_constraint_var(
            gradient, log_var, delta_max=self.ppo_delta_max
        )
    
    def record_update(self,
                      rpe: float,
                      reward_variance: float) -> None:
        """Record an update for potential adaptive epsilon calculation."""
        self._rpe_sum += rpe
        self._rpe_squared_sum += rpe ** 2
        self._n_updates += 1
    
    def reset(self) -> None:
        """Reset tracking state."""
        self._rpe_sum = 0.0
        self._rpe_squared_sum = 0.0
        self._n_updates = 0

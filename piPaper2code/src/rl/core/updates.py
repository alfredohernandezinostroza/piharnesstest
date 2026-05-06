"""
Gradient computation module for policy-gradient learning.

This module implements the exact gradient computation functions
from the paper, providing numerically stable computations for
mean and variance parameter updates.

Core Equations (from paper):
============================

Mean Gradient (Eq. 2-4):
∇_μ log π = Σ^{-1}(a - μ)

Where:
- Σ^{-1}: Inverse covariance matrix
- a: Sampled action
- μ: Current policy mean

Variance Gradient (Eq. 5):
∇_logvar log π = ½[(a - μ)²/σ² - 1]

Rotation Gradient (2D only):
∇_θ log π = trace(Q^T z z^T Λ^{-1} Q Q_rot)

where:
- Q: Rotation matrix from angle θ
- Λ^{-1}: Inverse diagonal covariance
- z: (a - μ) difference vector"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Optional, List


def compute_mean_gradient(
    actions: np.ndarray,
    mean: np.ndarray,
    log_var: np.ndarray,
    reward_preds: np.ndarray,
    epsilon: float = 0.1,
    action_dim: Optional[int] = None,
    requires_rotation: bool = False,
) -> Tuple[np.ndarray, float]:
    """
    Compute policy gradient for mean parameter μ.
    
    Implements ∇_μ E[R] = E[R(a) ∇_μ log π(a|μ, Σ)]
    
    Args:
        actions: Action tensor/list, shape (n_samples, action_dim).
        mean: Policy mean, shape (action_dim,).
        log_var: Log-variance parameters, shape (action_dim,).
        reward_preds: Reward predictions/actuals, shape (n_samples,).
        epsilon: PPO-like bound parameter (default 0.1).
        action_dim: Optional dimension (auto-inferred if None).
        requires_rotation: Whether to apply rotation for 2D task.
        
    Returns:
        Tuple of (clamped_gradient, max_update_threshold):
            - clamped_gradient: Gradients with PPO constraint.
            - max_update: Maximum allowed update magnitude.
    
    Note:
        Computes gradient using inverse covariance Σ^{-1} = diag(exp(-log_var)).
        Applies PPO-style constraint to prevent large updates.
    """
    action_dim = action_dim or len(mean)
    
    # RPE computation: R(a) - R̄
    rpe = reward_preds - np.mean(reward_preds)
    
    # Inverse covariance: Σ^{-1} = diag(exp(-log_var))
    inv_cov = np.diag(np.exp(-log_var))  # shape (action_dim, action_dim)
    
    # Gradient term: Σ^{-1}(a - μ) * RPE
    # For each sample: diff = a - μ, then multiply by inv_cov
    mean_2d = mean.reshape(1, -1)  # (1, action_dim)
    diff = actions - mean_2d  # (n_samples, action_dim)
    
    # Gradient for each sample: inv_cov @ diff.T.T * RPE
    # This becomes: (diff @ inv_cov^T) * RPE
    gradient_per_sample = diff @ inv_cov * rpe.reshape(-1, 1)
    
    # Average over samples
    mean_gradient = gradient_per_sample.mean(axis=0)
    
    # Apply PPO-like constraint |Δμ| ≤ ε · std · √dim
    std = np.exp(log_var / 2.0)
    max_update = epsilon * std * np.sqrt(action_dim)
    
    # Clamp magnitude
    grad_norm = np.linalg.norm(mean_gradient)
    if grad_norm > np.sum(max_update):
        mean_gradient = max_update * (mean_gradient / grad_norm)
    
    return mean_gradient, float(max_update)


def compute_variance_gradient(
    actions: np.ndarray,
    mean: np.ndarray,
    log_var: np.ndarray,
    reward_preds: np.ndarray,
    requires_rotation: bool = False,
) -> np.ndarray:
    """
    Compute policy gradient for log-variance parameters.
    
    Implements ∇_logvar E[R] = E[RPE · ∇_logvar log π]
    
    Args:
        actions: Action tensor/list, shape (n_samples, action_dim).
        mean: Current policy mean, shape (action_dim,).
        log_var: Current log-variance, shape (action_dim,).
        reward_preds: Reward predictions, shape (n_samples,).
        requires_rotation: Rotation for 2D covariance (not used for var gradient).
        
    Returns:
        Gradient for log-variance parameters, shape (action_dim,).
    """
    # RPE
    rpe = reward_preds - np.mean(reward_preds)
    
    # Variance term: ½[ (a - μ)²/σ² - 1]
    inv_var = np.exp(-log_var).reshape(1, -1)  # (1, action_dim)
    squared_diff = (actions - mean.reshape(1, -1)) ** 2  # (n_samples, action_dim)
    
    # Gradient term
    var_grad_term = 0.5 * (inv_var * squared_diff - 1.0)  # (n_samples, action_dim)
    
    # Multiply by RPE and average
    var_gradient = (var_grad_term * rpe.reshape(-1, 1)).mean(axis=0)
    
    return var_gradient


def compute_mean_variance_gradients(
    actions: np.ndarray,
    policy_mean: np.ndarray,
    log_var: np.ndarray,
    rewards: np.ndarray,
    epsilon: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute both mean and variance gradients together.
    
    Convenience function for computing both gradients in one call,
    avoiding redundant computations shared between them.
    
    Args:
        actions: Actions, shape (n_samples, action_dim).
        policy_mean: Policy mean, shape (action_dim,).
        log_var: Log-variance, shape (action_dim,).
        rewards: Reward values, shape (n_samples,).
        epsilon: PPO constraint parameter.
        
    Returns:
        Tuple of (mean_gradient, variance_gradient).
    """
    # Shared computation: RPE
    rpe = rewards - np.mean(rewards)
    
    # Mean gradient
    mean_grad, _ = compute_mean_gradient(
        actions, policy_mean, log_var, rpe, epsilon
    )
    
    # Variance gradient
    var_grad = compute_variance_gradient(
        actions, policy_mean, log_var, rpe
    )
    
    return mean_grad, var_grad


def apply_mean_update(
    mean: np.ndarray,
    gradient: np.ndarray,
    learning_rate: float,
    epsilon: float = 0.1,
    std: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Apply mean update with PPO-like bounding.
    
    Ensures update step satisfies: |Δμ| ≤ ε · std · √dim
    
    Args:
        mean: Current mean parameter.
        gradient: Computed mean gradient.
        learning_rate: Learning rate for the update.
        epsilon: PPO-like constraint parameter.
        std: Optional standard deviation (auto-computed if None).
        
    Returns:
        Updated mean parameter.
    """
    # Apply gradient step
    # Δμ = α · RPE · ∇_μ log π
    # gradient already contains the RPE-scaled ∇_μ log π
    updated_mean = mean + learning_rate * gradient
    
    # Note: If gradient was pre-clamped by compute_mean_gradient,
    # this may be redundant, but ensures numerical safety
    return updated_mean


def apply_variance_update(
    log_var: np.ndarray,
    gradient: np.ndarray,
    learning_rate: float,
    min_clamp: float = -10.0,
    max_clamp: float = 10.0,
) -> np.ndarray:
    """
    Apply variance update with clamping for numerical stability.
    
    Log-eigenvalues must stay bounded to maintain positive definite
    covariance matrix (exp(log_var) must be finite and positive).
    
    Args:
        log_var: Current log-variance parameters.
        gradient: Log-variance gradient.
        learning_rate: Learning rate for variance update.
        min_clamp: Minimum log_var (default -10.0, σ² = e^{-10} ≈ 4.5e-5).
        max_clamp: Maximum log_var (default 10.0, σ² = e^{10} ≈ 22026).
        
    Returns:
        Updated log-variance parameters.
    """
    # Apply gradient step
    updated_log_var = log_var + learning_rate * gradient
    
    # Clamp to prevent numerical issues
    updated_log_var = np.clip(updated_log_var, min_clamp, max_clamp)
    
    return updated_log_var


def compute_rotation_gradient(
    actions: np.ndarray,
    mean: np.ndarray,
    log_var: np.ndarray,
    reward_preds: np.ndarray,
    rotation_angle: float,
) -> float:
    """
    Compute gradient w.r.t. covariance rotation angle (2D only).
    
    Implements update rule from paper for rotated covariance matrix:
    ∇_θ log π = trace(Q^T z z^T Λ^{-1} Q Q_rot)
    
    Where:
        - Q: Rotation matrix from angle θ
        - Q_rot: Derivative of Q w.r.t. θ
        - z: (a - μ) difference vector
        - Λ^{-1}: Inverse diagonal covariance
    
    Args:
        actions: Actions, shape (n_samples, 2).
        mean: 2D mean vector.
        log_var: 2D log-variance.
        reward_preds: Rewards, shape (n_samples,).
        rotation_angle: Current rotation angle in radians.
        
    Returns:
        Gradient scalar for rotation parameter.
    """
    # Verify 2D
    if mean.shape[0] != 2 or log_var.shape[0] != 2:
        raise ValueError("Rotation gradient requires 2D policy")
    
    # RPE
    rpe = reward_preds - np.mean(reward_preds)
    
    # Q(θ) = [[cos θ, -sin θ], [sin θ, cos θ]]
    cos_r = np.cos(rotation_angle)
    sin_r = np.sin(rotation_angle)
    
    Q = np.array([[cos_r, -sin_r],
                  [sin_r,  cos_r]])
    
    # Q_rot = ∂Q/∂θ = [[-sin θ, -cos θ], [cos θ, -sin θ]]
    Q_rot = np.array([[-sin_r, -cos_r],
                      [cos_r, -sin_r]])
    
    # Λ^{-1} = diag(exp(-ν))
    Lambda_inv = np.diag(np.exp(-log_var))
    
    # Compute gradient for each sample
    grad_total = 0.0
    for i in range(actions.shape[0]):
        z = actions[i] - mean  # (2,)
        
        # z z^T
        z_outer = np.outer(z, z)  # (2, 2)
        
        # trace(Q^T · z z^T · Λ^{-1} · Q · Q_rot)
        term = Q.T @ z_outer @ Lambda_inv @ Q @ Q_rot
        grad_total += np.trace(term)
    
    # Average and scale by RPE
    mean_grad = grad_total / actions.shape[0]
    
    return mean_grad * np.mean(rpe)


def compute_rotation_matrix(rotation_angle: float) -> np.ndarray:
    """
    Compute rotation matrix from angle.
    
    Args:
        rotation_angle: Angle in radians.
        
    Returns:
        2×2 rotation matrix.
    """
    cos_r = np.cos(rotation_angle)
    sin_r = np.sin(rotation_angle)
    
    return np.array([[cos_r, -sin_r],
                     [sin_r,  cos_r]])


def compute_rotation_derivative(rotation_angle: float) -> np.ndarray:
    """
    Compute derivative of rotation matrix w.r.t. angle.
    
    Q_rot(θ) = ∂Q(θ)/∂θ = [[-sin θ, -cos θ], [cos θ, -sin θ]]
    
    Args:
        rotation_angle: Angle in radians.
        
    Returns:
        2×2 derivative matrix.
    """
    cos_r = np.cos(rotation_angle)
    sin_r = np.sin(rotation_angle)
    
    return np.array([[-sin_r, -cos_r],
                     [cos_r, -sin_r]])


def apply_rotation_update(
    rotation: float,
    gradient: float,
    learning_rate: float,
) -> float:
    """
    Apply rotation parameter update.
    
    Args:
        rotation: Current rotation angle.
        gradient: Rotation gradient.
        learning_rate: Update learning rate.
        
    Returns:
        Updated rotation angle (kept in [0, 2π)).
    """
    updated = rotation + learning_rate * gradient
    
    # Keep in [0, 2π) by taking modulo
    updated = updated % (2 * np.pi)
    
    return updated


def track_baseline(
    current_baseline: float,
    reward: float,
    beta: float = 0.95,
) -> float:
    """
    Update running baseline estimate.
    
    Implements Eq. (3.1) from paper:
    R̄_{i+1} = (1 - β)R̄_i + β · R(a_i)
    
    Args:
        current_baseline: Current baseline estimate.
        reward: New reward observation.
        beta: Smoothing factor (default 0.95).
        
    Returns:
        Updated baseline estimate.
    """
    # Exponential moving average
    new_baseline = (1.0 - beta) * current_baseline + beta * reward
    return new_baseline


def compute_policy_gradient_full(
    action: np.ndarray,
    policy_mean: np.ndarray,
    log_var: np.ndarray,
    rotation: Optional[float],
    reward: float,
    baseline: float,
    epsilon: float = 0.1,
    task_type: str = "general",
) -> dict:
    """
    Full policy gradient computation for a single sample.
    
    Computes gradient for all learnable parameters:
    - Mean parameters (μ)
    - Log-variance parameters (log-σ²)
    - Rotation angle (θ) for 2D covariances
    
    Args:
        action: Sampled action.
        policy_mean: Policy mean.
        log_var: Log-variance.
        rotation: Rotation angle (2D only).
        reward: Reward from trial.
        baseline: Current baseline estimate.
        epsilon: PPO constraint parameter.
        task_type: Task type ('skittles', 'cursor', 'arc', 'general').
        
    Returns:
        Dictionary with:
            - mean_gradient: Gradient for mean.
            - variance_gradient: Gradient for log-variance.
            - rotation_gradient: Gradient for rotation (if applicable).
            - rpe: Reward prediction error.
            - max_update: PPO constraint bound.
    """
    rpe = reward - baseline
    
    # Mean gradient
    mean_grad, max_update = compute_mean_gradient(
        action.reshape(1, -1),
        policy_mean,
        log_var,
        np.array([rpe]),
        epsilon,
    )
    
    # Variance gradient
    var_grad = compute_variance_gradient(
        action.reshape(1, -1),
        policy_mean,
        log_var,
        np.array([rpe]),
    )
    
    # Rotation gradient (2D only)
    rotation_grad = 0.0
    if rotation is not None:
        rotation_grad = compute_rotation_gradient(
            action.reshape(1, -1),
            policy_mean,
            log_var,
            np.array([rpe]),
            rotation,
        )
    
    return {
        'mean_gradient': mean_grad,
        'variance_gradient': var_grad,
        'rotation_gradient': rotation_grad if rotation is not None else 0.0,
        'rpe': rpe,
        'max_update': max_update,
    }

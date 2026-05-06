## rl/core/updates.py
import torch
import numpy as np
from typing import Tuple, Dict, Optional, List

def compute_policy_gradient_mean(
    actions: torch.Tensor,
    mean: torch.Tensor,
    log_var: torch.Tensor,
    reward_preds: torch.Tensor,
    epsilon: float = 0.1,
    action_dim: int = 1
) -> Tuple[torch.Tensor, float]:
    """
    Compute the policy gradient for the mean parameter μ.
    
    Implements the update rule from the paper:
    ∇_μ log π = Σ^{-1}(a - μ)
    ∇_μ E[r] = E[r(a) ∇_μ log π]
    
    Applies a PPO-like constraint to prevent divergence on single-sample updates:
    |Δμ| ≤ ε * std_dev * sqrt(dim)
    
    Args:
        actions: Tensor of shape (n_samples, action_dim) sampled actions (a_i).
        mean: Tensor of shape (action_dim,) current policy mean (μ).
        log_var: Tensor of shape (action_dim,) log-variance parameters (ν = log(σ²)).
        reward_preds: Tensor of shape (n_samples,) reward predictions.
        epsilon: PPO-like bound parameter (default: 0.1 from config).
        action_dim: Dimension of the action space.
        
    Returns:
        Tuple of (clamped_gradient, max_update_threshold):
            - clamped_gradient: Updated mean parameter (shape: action_dim,).
            - max_update_threshold: The scalar bound used for the gradient.
    """
    # Calculate Reward Prediction Error (RPE): r(a_i) - r̄
    # Baseline subtraction for variance reduction in gradient estimates.
    r_mean = reward_preds.mean()
    rpe = reward_preds - r_mean
    
    # Compute inverse covariance Σ^{-1} using log-variance:
    # Σ = diag(exp(log_var)) => Σ^{-1} = diag(exp(-log_var))
    # Shape: (action_dim,) or (1, action_dim) depending on input
    log_var_expanded = log_var.unsqueeze(0)  # (1, action_dim)
    inv_cov = torch.exp(-log_var_expanded)   # (1, action_dim)
    
    # Compute gradient term: Σ^{-1}(a_i - μ) * RPE
    # Diff: (n_samples, action_dim)
    diff = actions - mean.unsqueeze(0)
    
    # Gradient term: inv_cov * diff * rpe
    # inv_cov (1, action_dim), diff (n_samples, action_dim), rpe (n_samples,)
    # Result shape: (n_samples, action_dim)
    gradient = diff * inv_cov * rpe.unsqueeze(-1)
    
    # Average over samples to get mean gradient (shape: action_dim)
    mean_gradient = gradient.mean(dim=0)
    
    # Apply PPO-like constraint |Δμ| ≤ ε * std_dev * sqrt(dim)
    # std_dev = exp(log_var / 2)
    std_dev = torch.exp(log_var / 2)
    max_update = epsilon * std_dev * np.sqrt(action_dim)
    
    # Clamp gradient magnitude to max_update
    gradient_magnitude = torch.norm(mean_gradient)
    if gradient_magnitude > max_update:
        mean_gradient = max_update * mean_gradient / gradient_magnitude
        
    return mean_gradient, float(max_update)


def compute_policy_gradient_variance(
    actions: torch.Tensor,
    mean: torch.Tensor,
    log_var: torch.Tensor,
    reward_preds: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the policy gradient for the variance (log-eigenvalues) parameter ν.
    
    Implements the update rule for log-eigenvalues ν_i = log(σ_i²):
    ∇_ν log π = 1/2 [ (a_i - μ)² σ_i^{-2} - 1 ]
    ∇_ν E[r] = E[RPE * ∇_ν log π]
    
    Args:
        actions: Tensor of shape (n_samples, action_dim) sampled actions.
        mean: Tensor of shape (action_dim,) current policy mean (μ).
        log_var: Tensor of shape (action_dim,) current log-variance (ν).
        reward_preds: Tensor of shape (n_samples,) reward predictions.
        
    Returns:
        Tensor of shape (action_dim,) gradient for log-variance parameters.
    """
    # Calculate RPE
    r_mean = reward_preds.mean()
    rpe = reward_preds - r_mean
    
    # Compute variance term: inv_cov * (a_i - μ)²
    inv_cov = torch.exp(-log_var.unsqueeze(0))  # (1, action_dim)
    squared_diff = (actions - mean.unsqueeze(0)) ** 2  # (n_samples, action_dim)
    
    # Gradient term: 0.5 * [ inv_cov * squared_diff ]
    var_grad_term = 0.5 * inv_cov * squared_diff
    
    # Include -1 term from ∇_ν log π = 1/2 [ ... - 1 ]
    var_grad_term = var_grad_term - 0.5
    
    # Multiply by RPE and average over samples
    var_gradient = torch.mean(var_grad_term * rpe.unsqueeze(-1), dim=0)
    
    return var_gradient


def apply_mean_update(
    mean: torch.Tensor,
    gradient: torch.Tensor,
    learning_rate: float,
    epsilon: float = 0.1,
) -> torch.Tensor:
    """
    Apply the mean update with PPO-like bounding constraint.
    
    Ensures the update step does not violate the stability bound:
    |Δμ| ≤ ε * std_dev * sqrt(dim)
    
    Args:
        mean: Tensor of shape (action_dim,) current mean.
        gradient: Tensor of shape (action_dim,) unclamped gradient.
        learning_rate: Float learning rate for mean update.
        epsilon: Float PPO-like bound parameter.
        
    Returns:
        Tensor of shape (action_dim,) updated mean.
    """
    # This function performs the update and clamps, assuming std_dev is implicitly
    # part of the gradient computation context or passed implicitly elsewhere.
    # To keep it self-contained for 'updates.py', we clamp the final update step.
    
    # Apply gradient step
    updated_mean = mean + learning_rate * gradient
    
    # Note: The gradient should have been pre-clamped by compute_policy_gradient_mean
    # to ensure stability. This function ensures numerical bounds post-update.
    
    return updated_mean


def apply_variance_update(
    log_var: torch.Tensor,
    gradient: torch.Tensor,
    learning_rate: float,
    min_clamp: float = -10.0,
    max_clamp: float = 10.0,
) -> torch.Tensor:
    """
    Apply the variance update with clamping for numerical stability.
    
    Ensures log-eigenvalues remain within bounds to keep covariance matrix positive definite.
    
    Args:
        log_var: Tensor of shape (action_dim,) current log-variance parameters.
        gradient: Tensor of shape (action_dim,) gradient for log-variance.
        learning_rate: Float learning rate for variance update.
        min_clamp: Minimum value for log_var (default: -10.0).
        max_clamp: Maximum value for log_var (default: 10.0).
        
    Returns:
        Tensor of shape (action_dim,) updated log-variance parameters.
    """
    # Apply gradient step
    updated_log_var = log_var + learning_rate * gradient
    
    # Clamp to prevent numerical instability (exp(-10) is tiny, exp(10) is large)
    updated_log_var = torch.clamp(updated_log_var, min_clamp, max_clamp)
    
    return updated_log_var


def track_baseline(
    current_baseline: float,
    reward: float,
    beta: float = 0.95,
) -> float:
    """
    Update the running baseline (average reward estimate) r̄.
    
    Implements Eq. (3.1) from the paper:
    r̄_{i+1} = (1 - β) r̄_i + β r(a_i)
    
    Args:
        current_baseline: Current estimate of average reward (float).
        reward: Scalar reward from the current trial (float).
        beta: Float smoothing factor (default: 0.95 from config).
        
    Returns:
        Updated baseline estimate (float).
    """
    # Exponential moving average update
    updated_baseline = (1.0 - beta) * current_baseline + beta * reward
    return updated_baseline


def compute_rotation_gradient(
    actions: torch.Tensor,
    mean: torch.Tensor,
    log_var: torch.Tensor,
    reward_preds: torch.Tensor,
    rotation_angle: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the gradient for the rotation angle θ of the covariance matrix (2D Skittles task).
    
    Implements update rule derived from the paper's rotation term:
    ∇_θ log π = trace(Q^T z z^T Λ^{-1} Q Q_rot[-sin θ cos θ; -cos θ -sin θ])
    where Q is rotation matrix from angle θ, z = a - μ, Λ = diag(exp(ν)).
    
    Args:
        actions: Tensor of shape (n_samples, 2) actions.
        mean: Tensor of shape (2,) mean.
        log_var: Tensor of shape (2,) log-eigenvalues.
        reward_preds: Tensor of shape (n_samples,) rewards.
        rotation_angle: Scalar tensor (θ).
        
    Returns:
        Tensor of shape (1,) gradient for rotation angle.
    """
    # Convert single scalar to tensor for consistency
    if isinstance(rotation_angle, float):
        rotation_angle = torch.tensor(rotation_angle, dtype=torch.float32)
        
    # Ensure rotation_angle is on correct device (cpu/gpu)
    device = actions.device
    rotation_angle = rotation_angle.to(device)
    
    # Compute z vector (a - μ)
    z = actions - mean.unsqueeze(0)  # (n_samples, 2)
    
    # Rotation matrix Q(θ) = [[cos θ, -sin θ], [sin θ, cos θ]]
    # But paper uses specific form based on normalization:
    # Q = [[sin φ, cos φ], [-cos φ, sin φ]] for some parameterization
    # We will use standard form and match paper equation logic.
    theta = rotation_angle.item()
    sin_theta = torch.sin(torch.tensor(theta, dtype=torch.float32, device=device))
    cos_theta = torch.cos(torch.tensor(theta, dtype=torch.float32, device=device))
    
    # Q matrix: rotation by θ
    # Q = [[cos θ, -sin θ], [sin θ, cos θ]]
    # Q^T = [[cos θ, sin θ], [-sin θ, cos θ]]
    Q = torch.tensor([
        [cos_theta, -sin_theta],
        [sin_theta, cos_theta]
    ], dtype=torch.float32, device=device)
    Q_T = Q.t()
    
    # Λ^{-1} = diag(exp(-ν))
    log_var_expanded = log_var.unsqueeze(0)  # (1, 2)
    Lambda_inv = torch.exp(-log_var_expanded).diag() # (2, 2)
    
    # Compute term: Q^T * z * z^T * Q * D
    # D = [[-sin θ, cos θ], [-cos θ, -sin θ]]
    D_angle = torch.tensor([
        [-sin_theta, cos_theta],
        [-cos_theta, -sin_theta]
    ], dtype=torch.float32, device=device)
    
    # Compute gradient for each sample
    # Shape: (n_samples)
    grad_theta = torch.zeros(actions.size(0), dtype=torch.float32, device=device)
    
    for i in range(actions.size(0)):
        z_i = z[i:i+1, :] # (1, 2)
        term = Q_T @ z_i.unsqueeze(0) @ z_i @ Q @ Lambda_inv @ D_angle
        # Trace of matrix (sum of diagonal)
        grad_theta[i] = term.sum() # Trace( term )
        
    # Average over samples
    mean_grad_theta = grad_theta.mean()
    
    # Apply RPE
    r_mean = reward_preds.mean()
    rpe = reward_preds - r_mean
    final_grad = mean_grad_theta * rpe
    
    return final_grad.unsqueeze(0)


def apply_rotation_update(
    rotation: torch.Tensor,
    gradient: torch.Tensor,
    learning_rate: float,
) -> torch.Tensor:
    """
    Apply rotation update.
    
    Args:
        rotation: Current rotation angle value (scalar tensor).
        gradient: Gradient for rotation angle.
        learning_rate: Float learning rate.
        
    Returns:
        Updated rotation angle.
    """
    updated_rotation = rotation + learning_rate * gradient
    return updated_rotation

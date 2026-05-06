"""
Type definitions and data structures for the Policy-Gradient Motor Skill Learning project.

This module defines the core data structures used throughout the codebase,
ensuring type safety and consistent data handling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch


@dataclass
class Action:
    """
    Represents an action sampled from the policy.
    
    An action is a point in the action space, corresponding to specific
    values for the policy parameters being learned.
    
    Attributes:
        values: Numpy array of action values, shape (action_dim,).
        state: Optional state that determined this action (e.g., target angle).
        
    Example:
        For skittles task: Action(values=np.array([velocity, angle]))
        For cursor task: Action(values=np.array([left_x, left_y, right_x, right_y]))
    """
    
    values: np.ndarray
    state: Optional[np.ndarray] = None
    
    def __post_init__(self):
        """Validate action values are numpy arrays."""
        if not isinstance(self.values, np.ndarray):
            self.values = np.array(self.values, dtype=np.float64)
    
    @property
    def dim(self) -> int:
        """Return the dimensionality of this action."""
        return len(self.values)
    
    def to_tensor(self) -> torch.Tensor:
        """Convert action to PyTorch tensor."""
        return torch.tensor(self.values, dtype=torch.float32)
    
    def __repr__(self) -> str:
        """String representation for debugging."""
        return f"Action(values={self.values.tolist()})"


@dataclass
class TrialResult:
    """
    Result from a single learning trial.
    
    Encapsulates the action taken, the resulting reward, and the state
    that informed the action (if any).
    
    Attributes:
        action: The Action sampled on this trial.
        reward: Scalar reward received after executing the action.
        state: The state/context that led to this action (for state-dependent policies).
        success: Boolean indicating binary success (where applicable).
        
    Note:
        The reward is the scalar value indicating performance quality. In some
        tasks, success can be derived from whether the reward exceeds a threshold.
    """
    
    action: Action
    reward: float
    state: Optional[np.ndarray] = None
    meta: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        """Initialize metadata dict if None."""
        if self.meta is None:
            self.meta = {}
    
    @property
    def is_success(self) -> bool:
        """Return True if this trial achieved success (task-dependent)."""
        return self.meta.get('success', False)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            'action': self.action.values.tolist(),
            'reward': self.reward,
            'state': self.state.tolist() if self.state is not None else None,
            'meta': self.meta
        }
    
    def __repr__(self) -> str:
        """String representation for debugging."""
        return f"TrialResult(action={self.action.values}, reward={self.reward:.4f})"


@dataclass 
class PolicyState:
    """
    Complete state of the policy parameters at a given training step.
    
    Represents the learnable parameters of the Gaussian policy:
    - mean (μ): Central tendency of action distribution
    - log_var (ν): Log-variance parameters (for numerical stability)
    - rotation (θ): For 2D covariance rotation (skittles-specific)
    
    Attributes:
        mean: Policy mean, shape (action_dim,).
        log_var: Log of variance parameters, shape (action_dim,).
        rotation: Rotation angle for covariance matrix (optional, for 2D).
        
    Note:
        Parameters are stored as log-variance for numerical stability, ensuring
        that variance is always positive (exp(log_var) > 0).
    """
    
    mean: np.ndarray
    log_var: np.ndarray
    rotation: Optional[float] = None
    
    def __post_init__(self):
        """Validate dimensions."""
        if self.mean.shape != self.log_var.shape:
            raise ValueError(f"Mean and log_var shapes must match: {self.mean.shape} vs {self.log_var.shape}")
        
        dim = self.mean.shape[0]
        self.log_var: np.ndarray = np.asarray(self.log_var, dtype=np.float64).reshape(dim)
        self.mean: np.ndarray = np.asarray(self.mean, dtype=np.float64).reshape(dim)
    
    @property
    def var(self) -> np.ndarray:
        """Compute variance from log-variance (exponentiated)."""
        return np.exp(self.log_var)
    
    @property
    def std(self) -> np.ndarray:
        """Compute standard deviation from log-variance."""
        return np.exp(self.log_var / 2.0)
    
    @property
    def covariance(self) -> np.ndarray:
        """
        Compute covariance matrix.
        
        For 2D tasks with rotation, this includes the rotation component.
        For higher dimensions, returns diagonal covariance.
        """
        dim = self.mean.shape[0]
        cov = np.diag(self.var)
        
        # Apply rotation for 2D skittles task
        if dim == 2 and self.rotation is not None:
            cos_r = np.cos(self.rotation)
            sin_r = np.sin(self.rotation)
            Q = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
            cov = Q @ cov @ Q.T
        
        return cov
    
    @property
    def log_covariance(self) -> np.ndarray:
        """log-variance values for gradient computations."""
        return self.log_var.copy()
    
    @property
    def inverse_covariance(self) -> np.ndarray:
        """Inverse of the covariance matrix."""
        dim = self.mean.shape[0]
        if dim == 2 and self.rotation is not None:
            # Apply rotation to inverse covariance
            cos_r = np.cos(self.rotation)
            sin_r = np.sin(self.rotation)
            Q = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
            inv_diag = np.diag(np.exp(-self.log_var))
            return (1 / self.var @ Q.T) @ Q
        return np.diag(1.0 / self.var)
    
    @property
    def n_params(self) -> int:
        """Return total number of policy parameters being optimized."""
        base_params = len(self.mean)
        return base_params + len(self.log_var) + (1 if self.rotation is not None else 0)
    
    def to_tensor(self) -> Dict[str, torch.Tensor]:
        """Convert policy state to PyTorch tensors."""
        tensors = {
            'mean': torch.tensor(self.mean, dtype=torch.float32),
            'log_var': torch.tensor(self.log_var, dtype=torch.float32)
        }
        if self.rotation is not None:
            tensors['rotation'] = torch.tensor(self.rotation, dtype=torch.float32)
        return tensors
    
    def __repr__(self) -> str:
        """String representation for debugging."""
        rotation_str = f", rotation={self.rotation:.3f}" if self.rotation is not None else ""
        return f"PolicyState(mean={self.mean}, log_var={self.log_var}{rotation_str})"


@dataclass
class LearningHistory:
    """
    Tracks the progression of learning over training trials.
    
    Maintains historical records of rewards, policy parameters, and 
    trial outcomes to enable analysis of learning dynamics.
    
    Attributes:
        trials: List of all TrialResult objects.
        means: List of policy mean values at each step.
        variances: List of policy variances at each step.
        log_variances: List of log-variance values for better visualization.
        baseline_values: List of running baseline estimates.
    
    Example:
        >>> history = LearningHistory()
        >>> history.append(result, policy_state, baseline)
        >>> analysis = compute_tnc_costs(history)
    """
    
    trials: List[TrialResult] = field(default_factory=list)
    means: List[np.ndarray] = field(default_factory=list)
    variances: List[np.ndarray] = field(default_factory=list)
    log_variances: List[np.ndarray] = field(default_factory=list)
    baseline_values: List[float] = field(default_factory=list)
    episode_rewards: List[float] = field(default_factory=list)
    
    def append(self, result: TrialResult, 
               policy_state: PolicyState,
               baseline: float) -> None:
        """
        Append a single trial result to the history.
        
        Args:
            result: The result from executing a trial.
            policy_state: Current policy parameters.
            baseline: Current estimate of average reward.
        """
        self.trials.append(result)
        self.means.append(policy_state.mean.copy())
        self.variances.append(policy_state.var.copy())
        self.log_variances.append(policy_state.log_var.copy())
        self.baseline_values.append(baseline)
        
        # Track episode-level metrics
        if result.meta.get('episode_reward') is not None:
            self.episode_rewards.append(result.meta['episode_reward'])
    
    def get_rewards(self) -> np.ndarray:
        """Extract reward sequence as numpy array."""
        return np.array([t.reward for t in self.trials])
    
    def get_means(self) -> np.ndarray:
        """Extract mean sequence as stacked numpy array."""
        return np.stack(self.means, axis=0)
    
    def get_variances(self) -> np.ndarray:
        """Extract variance sequence as stacked numpy array."""
        return np.stack(self.variances, axis=0)
    
    def get_means_over_time(self, axis: int = -1) -> np.ndarray:
        """
        Compute mean value over time for each action dimension.
        
        Args:
            axis: Dimension along which to compute mean.
            
        Returns:
            Average mean values across all trials.
        """
        return np.mean(self.get_means(), axis=0)
    
    def get_variance_over_time(self) -> np.ndarray:
        """Compute average variance over time."""
        return np.mean(self.get_variances(), axis=0)
    
    def get_block_stats(self, block_size: int) -> List[Dict[str, float]]:
        """
        Compute statistics over training blocks.
        
        Args:
            block_size: Size of each block for analysis.
            
        Returns:
            List of dicts with 'block_idx', 'mean_reward', 'std_reward', 'n_trials'.
        """
        stats = []
        n_blocks = len(self.trials) // block_size
        
        for b in range(n_blocks):
            start = b * block_size
            end = min((b + 1) * block_size, len(self.trials))
            block_rewards = [self.trials[i].reward for i in range(start, end)]
            
            stats.append({
                'block_idx': b,
                'mean_reward': float(np.mean(block_rewards)),
                'std_reward': float(np.std(block_rewards)),
                'n_trials': len(block_rewards)
            })
        
        return stats
    
    def compute_learning_rate(self, window: int = 100) -> float:
        """
        Compute effective learning rate from policy changes.
        
        Args:
            window: Window size for computing average change.
            
        Returns:
            Estimated learning rate.
        """
        if len(self.means) < 2:
            return 0.0
        
        diffs = np.diff(self.get_means(), axis=0)
        avg_change = np.mean(np.abs(diffs[-window:]))
        return float(avg_change)
    
    def compute_convergence(self, threshold: float = 1e-4) -> bool:
        """
        Check if learning has converged based on reward stability.
        
        Args:
            threshold: Threshold for reward variance to consider convergence.
            
        Returns:
            True if learning appears to have converged.
        """
        if len(self.trials) < 100:
            return False
        
        # Check last 200 trials for stability
        recent_rewards = self.get_rewards()[-200:]
        variance = np.var(recent_rewards)
        return variance < threshold
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Compute summary statistics of learning history.
        
        Returns:
            Dictionary with key metrics including final performance,
            convergence status, and learning progress.
        """
        return {
            'total_trials': len(self.trials),
            'final_reward': float(self.get_rewards()[-1]),
            'mean_reward': float(np.mean(self.get_rewards())),
            'std_reward': float(np.std(self.get_rewards())),
            'max_reward': float(np.max(self.get_rewards())),
            'min_reward': float(np.min(self.get_rewards())),
            'converged': self.compute_convergence(),
            'final_mean': self.get_means()[-1].tolist(),
            'final_variance': self.get_variances()[-1].tolist()
        }
    
    def __len__(self) -> int:
        """Return number of trials recorded."""
        return len(self.trials)
    
    def __repr__(self) -> str:
        """String representation."""
        n = len(self.trials)
        final = self.get_rewards()[-1] if n > 0 else 0
        return f"LearningHistory(trials={n}, final_reward={final:.4f})"


@dataclass
class TaskParameters:
    """
    Parameters specific to a task that affect reward computation.
    
    Encapsulates task-specific constants and settings that define
    the learning environment.
    
    Attributes:
        name: Name of the task (skittles, cursor, arc).
        physics_params: Physical parameters for simulation.
        action_bounds: Bounds for valid actions (if any).
        reward_function_type: Type of reward function used.
    """
    
    name: str
    physics_params: Dict[str, float]
    action_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
    reward_function_type: str = "distance"
    
    def __repr__(self) -> str:
        return f"TaskParameters(name={self.name}, physics={self.physics_params})"


# Type aliases for common patterns
RewardFunction = callable
GradientComputation = callable
PolicySample = Tuple[np.ndarray, torch.Tensor]  # (action, log_prob)

__all__ = [
    "Action",
    "TrialResult",
    "PolicyState",
    "LearningHistory",
    "TaskParameters",
    "RewardFunction",
    "GradientComputation",
    "PolicySample",
]

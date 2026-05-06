"""
Running baseline tracker for reward prediction error computation.

Implements the baseline subtraction technique used in policy-gradient
learning to reduce gradient variance. The baseline provides a running
estimate of recent average rewards.

Formula from paper Eq. (3.1):
R̄_{i+1} = (1 - β)R̄_i + β R(a_i)

Where β = 0.95 is the smoothing factor.
"""

from __future__ import annotations

import numpy as np
from typing import Optional


class RunningBaseline:
    """
    Running estimate of average rewards for RPE baseline.
    
    Maintains an exponentially moving average of recent rewards that
    serves as the baseline R̄ in the reward prediction error calculation:
    
    RPE(a) = R(a) - R̄
    
    This baseline subtraction significantly reduces gradient variance
    in policy updates while not introducing bias in expectation.
    
    Attributes:
        alpha: Smoothing parameter β (default 0.95).
        initial_value: Starting value for baseline estimate.
        current: Current baseline estimate.
        history: Running history of baseline values.
        
    Example:
        >>> baseline = RunningBaseline(alpha=0.95)
        >>> baseline.update(reward=2.5, alpha_override=0.95)
        >>> baseline.current
        2.5
        >>> baseline.update(reward=-1.0)
        >>> fbaseline.current
        0.9
    """
    
    def __init__(
        self, 
        initial_value: float = 0.0,
        alpha: float = 0.95,
        warm_up_trials: int = 10,
        use_ewma: bool = True,
    ):
        """
        Initialize running baseline tracker.
        
        Args:
            initial_value: Starting baseline value (default 0).
            alpha: Exponential smoothing factor β (0.95 = longer memory).
                   Range: 0 < α ≤ 1
            warm_up_trials: Number of trials before baseline becomes useful.
            use_ewma: Whether to use exponential weighted moving average.
        
        Note:
            A high α value (close to 1) gives more weight to recent rewards,
            making the baseline track recent performance. A lower α provides
            a longer-term average.
        """
        if not 0.0 < alpha <= 1.0:
            raise ValueError("Alpha must be in (0, 1]")
        
        self.alpha = alpha
        self.initial_value = initial_value
        self._current = initial_value
        self._history: list = [initial_value]
        self._warm_up_trials = warm_up_trials
        self._trial_count = 0
        self._use_ewma = use_ewma
    
    @property
    def initial_value(self) -> float:
        """Initial baseline value."""
        return self._initial
    
    @initial_value.setter
    def initial_value(self, value: float) -> None:
        """Set initial value."""
        self._initial = float(value)
        self._current = value
    
    @property
    def current(self) -> float:
        """Current baseline estimate."""
        return self._current
    
    @current.setter
    def current(self, value: float) -> None:
        """Manually set current baseline (for testing)."""
        self._current = float(value)
    
    @property
    def history(self) -> list:
        """History of baseline estimates."""
        return self._history.copy()
    
    def update(self, 
               reward: float,
               alpha_override: Optional[float] = None) -> float:
        """
        Update baseline with new reward observation.
        
        Implements: R̄_{i+1} = (1 - β)R̄_i + β R(a_i)
        
        Args:
            reward: Reward from current trial.
            alpha_override: Temporary alpha value (if None, use self.alpha).
            
        Returns:
            Updated baseline value.
        """
        self._trial_count += 1
        
        if alpha_override is not None:
            alpha = alpha_override
        else:
            alpha = self.alpha
        
        # Exponential moving average update
        # This is the core learning rule from the paper
        self._current = (1 - alpha) * self._current + alpha * reward
        
        # Store in history
        self._history.append(self._current)
        
        return self._current
    
    def compute_rpe(self, reward: float) -> float:
        """
        Compute Reward Prediction Error for current reward.
        
        RPE = Reward - Baseline
        
        Args:
            reward: Current trial reward.
            
        Returns:
            Reward prediction error scalar.
        """
        return reward - self._current
    
    @property
    def warm_up_complete(self) -> bool:
        """Check if warm-up period is complete."""
        return self._trial_count >= self._warm_up_trials
    
    @property
    def effective_samples(self) -> int:
        """
        Estimate of effective samples in the EWMA.
        
        For EWMA with parameter β:
        effective_samples ≈ 1 / (1 - β)
        """
        return int(1.0 / (1 - self.alpha))
    
    def compute_reward_variance(self, window: int = 100) -> float:
        """
        Compute variance of recent baseline values.
        
        Args:
            window: Number of recent baseline values to consider.
            
        Returns:
            Variance of baseline over the window.
        """
        if len(self._history) < window:
            values = self._history
        else:
            values = self._history[-window:]
        return float(np.var(values)) if len(values) > 1 else 0.0
    
    def reset(self) -> None:
        """Reset baseline to initial value."""
        self._current = self._initial
        self._history = [self._initial]
        self._trial_count = 0
    
    def set(self, value: float) -> None:
        """Set baseline to specific value."""
        self._current = value
        self._history.append(value)
    
    def get_state(self) -> dict:
        """
        Get serializable state.
        
        Returns:
            Dictionary containing current, initial, and trial count.
        """
        return {
            'current': float(self._current),
            'initial_value': float(self._initial),
            'alpha': float(self.alpha),
            'trial_count': int(self._trial_count),
            'n_history': len(self._history)
        }
    
    def load_state(self, state: dict) -> None:
        """
        Load state from dictionary.
        
        Args:
            state: State dictionary from get_state().
        """
        self._current = state['current']
        self._trial_count = state['trial_count']
        self._initial = state['initial_value']
        self.alpha = state['alpha']
    
    def __repr__(self) -> str:
        """String representation."""
        return (f"RunningBaseline(current={self._current:.2f}, "
                f"alpha={self.alpha}, trials={self._trial_count})")


class RewardPredictionErrorTracker:
    """
    Extended tracking of reward prediction errors beyond simple baseline.
    
    Maintains statistics about RPEs including:
    - Mean RPE
    - RPE variance
    - Positive vs negative RPE counts
    - Moving average of RPE magnitude
    """
    
    def __init__(self,
                 window_size: int = 1000):
        """
        Initialize RPE tracker.
        
        Args:
            window_size: Rolling window size for statistics.
        """
        self.window_size = window_size
        self._rpe_buffer: list = []
        self._total_rpe_squared: float = 0.0
        self._n_updates: int = 0
    
    def add(self, reward: float, baseline: float) -> float:
        """
        Add RPE to tracker.
        
        Args:
            reward: Reward from trial.
            baseline: Baseline to subtract.
            
        Returns:
            Computed RPE.
        """
        rpe = reward - baseline
        self._total_rpe_squared += rpe ** 2
        self._n_updates += 1
        
        # Rolling window
        self._rpe_buffer.append(rpe)
        if len(self._rpe_buffer) > self.window_size:
            self._rpe_buffer.pop(0)
        
        return rpe
    
    @property
    def mean_rpe(self) -> float:
        """Mean RPE over tracked window."""
        if not self._rpe_buffer:
            return 0.0
        return float(np.mean(self._rpe_buffer))
    
    @property
    def variance_rpe(self) -> float:
        """Variance of RPEs."""
        if not self._rpe_buffer:
            return 0.0
        return float(np.var(self._rpe_buffer))
    
    @property
    def n_positive_rpes(self) -> int:
        """Count of positive RPEs."""
        return sum(1 for rpe in self._rpe_buffer if rpe > 0)
    
    @property
    def n_negative_rpes(self) -> int:
        """Count of negative RPEs."""
        return sum(1 for rpe in self._rpe_buffer if rpe < 0)
    
    @property
    def rpe_magnitude_mean(self) -> float:
        """Mean absolute RPE magnitude."""
        if not self._rpe_buffer:
            return 0.0
        return float(np.mean(np.abs(self._rpe_buffer)))
    
    def reset(self) -> None:
        """Clear tracking state."""
        self._rpe_buffer = []
        self._total_rpe_squared = 0.0
        self._n_updates = 0

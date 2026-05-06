"""
Bias-Variance Analysis for motor skill learning.

This module implements the bias-variance decomposition of performance error
as described in the paper. This analysis characterizes how learning occurs
by separating the contributions of bias (systematic error) and variance
(random error) to overall performance improvement.

The paper finds that most practice-based improvement comes from variance
reduction, not bias reduction - meaning learners first learn the correct
target (mean) and then refine their consistency (variance).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional
import warnings


@dataclass
class BiasVarStats:
    """
    Statistics from bias-variance decomposition.
    
    Attributes:
        bias: Average squared systematic error per block.
        variance: Average variance around the mean per block.
        total: Total error (sum of bias and variance).
        bias_per_block: Per-block bias values.
        variance_per_block: Per-block variance values.
        n_blocks: Number of blocks analyzed.
    """
    bias: float
    variance: float
    total: float
    bias_per_block: List[float]
    variance_per_block: List[float]
    n_blocks: int
    
    def to_dict(self) -> Dict[str, any]:
        """Convert to serializable dict."""
        return {
            'bias': float(self.bias),
            'variance': float(self.variance),
            'total': float(self.total),
            'bias_per_block': self.bias_per_block,
            'variance_per_block': self.variance_per_block,
            'n_blocks': self.n_blocks
        }
    
    def __repr__(self) -> str:
        bias_contrib = (self.bias / self.total * 100) if self.total > 0 else 0
        var_contrib = (self.variance / self.total * 100) if self.total > 0 else 0
        return (f"BiasVarStats(bias={self.bias:.3f}, var={self.variance:.3f}, "
                f"total={self.total:.3f}, bias%={bias_contrib:.1f}%, var%={var_contrib:.1f}%)")


class BiasVarianceAnalyzer:
    """
    Analyzer for bias-variance decomposition over training.
    
    Computes how performance error decomposes into:
    1. Bias: Squared average angular deviation from target (systematic error)
    2. Variance: Variance of angular deviations around the mean (random error)
    
    This decomposition reveals whether learning improves by:
    - Reducing bias (learning the correct target)
    - Reducing variance (executing more consistently)
    """
    
    def __init__(self, 
                 block_size: int = 60,
                 normalize_angles: bool = True,
                 angular_bins: int = 36):
        """
        Initialize bias-variance analyzer.
        
        Args:
            block_size: Number of trials per block (default: 60).
            normalize_angles: Whether to normalize angles to [-π, π].
            angular_bins: Number of bins for angle histogram (for visualization).
        """
        self.block_size = block_size
        self.normalize_angles = normalize_angles
        self.angular_bins = angular_bins
        
        self._bias_per_block: List[float] = []
        self._variance_per_block: List[float] = []
        self._n_blocks: int = 0
    
    def compute_bias_variance(self,
                              angular_errors: np.ndarray,
                              block_size: Optional[int] = None) -> BiasVarStats:
        """
        Compute bias-variance decomposition from angular error data.
        
        For a given target angle, computes the mean squared angular error
        and decomposes it into:
            MSE = Bias² + Variance
        
        Where:
            Bias² = (mean angular deviation)²
            Variance = Var(angular deviations)
        
        Args:
            angular_errors: Array of angular errors (differences from ideal target),
                           shape (n_trials,). Positive = one direction error,
                           negative = opposite direction.
            block_size: Number of trials per block (optional, uses default if None).
            
        Returns:
            BiasVarStats object with decomposed values.
        """
        block_size = block_size or self.block_size
        self._reset()
        
        n_trials = len(angular_errors)
        self._n_blocks = n_trials // block_size
        
        if self.normalize_angles:
            angular_errors = self._normalize_angles(angular_errors)
        
        # Compute per-block bias and variance
        for i in range(self._n_blocks):
            start = i * block_size
            end = min((i + 1) * block_size, n_trials)
            
            block_errors = angular_errors[start:end]
            
            # Compute metrics
            mean_error = np.mean(block_errors)
            variance = float(np.var(block_errors))
            
            # Bias = mean squared error (squared systematic deviation from goal)
            bias = mean_error ** 2
            
            self._bias_per_block.append(float(bias))
            self._variance_per_block.append(float(variance))
        
        # Return summary
        return BiasVarStats(
            bias=float(np.mean(self._bias_per_block)),
            variance=float(np.mean(self._variance_per_block)),
            total=float(np.mean(self._bias_per_block) + np.mean(self._variance_per_block)),
            bias_per_block=self._bias_per_block.copy(),
            variance_per_block=self._variance_per_block.copy(),
            n_blocks=self._n_blocks
        )
    
    def compute_bias_variance_from_rewards(self,
                                           rewards: np.ndarray,
                                           target_performance: float = 0.0,
                                           block_size: Optional[int] = None) -> BiasVarStats:
        """
        Compute bias-variance from performance (reward) data.
        
        This is a proxy method when angular error data is not available,
        using performance as a proxy.
        
        Args:
            rewards: Performance scores per trial.
            target_performance: Ideal performance score (default: 0).
            block_size: Trials per block.
            
        Returns:
            BiasVarStats computed on performance data.
        """
        block_size = block_size or self.block_size
        self._reset()
        
        n_trials = len(rewards)
        self._n_blocks = n_trials // block_size
        errors = rewards - target_performance
        
        for i in range(self._n_blocks):
            start = i * block_size
            end = min((i + 1) * block_size, n_trials)
            
            block_errors = errors[start:end]
            
            # Treat as if these are angular errors
            mean_error = np.mean(block_errors)
            variance = float(np.var(block_errors))
            
            bias = mean_error ** 2
            self._bias_per_block.append(float(bias))
            self._variance_per_block.append(float(variance))
        
        return BiasVarStats(
            bias=float(np.mean(self._bias_per_block)),
            variance=float(np.mean(self._variance_per_block)),
            total=float(np.mean(self._bias_per_block) + np.mean(self._variance_per_block)),
            bias_per_block=self._bias_per_block.copy(),
            variance_per_block=self._variance_per_block.copy(),
            n_blocks=self._n_blocks
        )
    
    def _normalize_angles(self, errors: np.ndarray) -> np.ndarray:
        """
        Normalize angles to [-π, π].
        
        Args:
            errors: Angular errors in any units.
            
        Returns:
            Normalized errors in [-π, π].
        """
        return (errors + np.pi) % (2 * np.pi) - np.pi
    
    def _reset(self) -> None:
        """Reset internal state."""
        self._bias_per_block = []
        self._variance_per_block = []
    
    def compute_contribution_percentages(self, stats: BiasVarStats) -> Dict[str, float]:
        """
        Compute percentage contributions of bias and variance.
        
        Args:
            stats: BiasVarStats from compute_* method.
            
        Returns:
            Dictionary with 'bias_percent' and 'variance_percent'.
        """
        total = stats.total
        if total > 0:
            return {
                'bias_percent': (stats.bias / total) * 100,
                'variance_percent': (stats.variance / total) * 100
            }
        else:
            return {
                'bias_percent': 0.0,
                'variance_percent': 0.0
            }
    
    def get_block_analysis(self) -> List[Dict[str, float]]:
        """
        Get detailed analysis for each block.
        
        Returns:
            List of dicts with block_idx, bias, variance, total for each block.
        """
        return [
            {
                'block_idx': i,
                'bias': float(b),
                'variance': float(v),
                'total': float(b + v)
            }
            for i, (b, v) in enumerate(zip(self._bias_per_block, self._variance_per_block))
        ]


def compute_bias_variance(angular_errors: np.ndarray,
                          **kwargs) -> BiasVarStats:
    """
    Convenience function for bias-variance analysis.
    
    Args:
        angular_errors: Angular error data.
        **kwargs: Additional parameters passed to BiasVarianceAnalyzer.
        
    Returns:
        BiasVarStats with decomposition results.
    """
    analyzer = BiasVarianceAnalyzer(**kwargs)
    return analyzer.compute_bias_variance(angular_errors)

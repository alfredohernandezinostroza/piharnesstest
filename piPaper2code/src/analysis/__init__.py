"""
Analysis module for post-training evaluation.

This module provides tools to analyze learning progress using metrics like:
- TNC Cost Decomposition: Translation, Normal, and Covariance costs
- Bias-Variance Analysis: Decomposition of performance error

These metrics are described in the paper and provide insight into
how learning progresses over time.
"""

from .tnc_costs import TNCAnalyzer, compute_tnc_costs
from .bias_variance import BiasVarianceAnalyzer, compute_bias_variance
from .metrics import compute_metrics_summary, TNCStats, BiasVarStats

__all__ = [
    "TNCAnalyzer",
    "TNCStats",
    "compute_tnc_costs",
    "BiasVarianceAnalyzer", 
    "BiasVarStats",
    "compute_bias_variance",
    "compute_metrics_summary",
]

"""
Reinforcement Learning module for Policy-Gradient Motor Skill Learning.

This module contains:
- GaussianPolicy: Parameterized Gaussian policy implementation
- RunningBaseline: RPE baseline tracker
- Gradient updates: Mean and variance update functions
- PPO constraints: Stability constraints for trial-by-trial learning
"""

from .policy import GaussianPolicy, PolicyState
from .baseline import RunningBaseline
from .core.updates import (
    compute_mean_gradient,
    compute_variance_gradient,
    apply_ppo_constraint,
    update_baseline,
    compute_rotation_gradient
)
from .core.ppo_constraints import apply_ppo_constraint_mean, apply_ppo_constraint_var

__all__ = [
    'GaussianPolicy',
    'PolicyState',
    'RunningBaseline',
    'compute_mean_gradient',
    'compute_variance_gradient',
    'apply_ppo_constraint',
    'update_baseline',
    'compute_rotation_gradient',
    'apply_ppo_constraint_mean',
    'apply_ppo_constraint_var',
]

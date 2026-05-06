"""
Training module for Policy-Gradient Motor Skill Learning.

This module implements the complete training loop that orchestrates:
1. Task execution (action sampling, reward computation)
2. Policy parameter updates (mean and covariance)
3. Baseline tracking (RPE computation)
4. Progress logging and history recording

The training follows a trial-by-trial update scheme with batch size = 1.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Callable, Optional, Tuple
from abc import ABC, abstractmethod

from ..rl.policy import GaussianPolicy, PolicyState
from ..rl.baseline import RunningBaseline
from ..rl.core.updates import (
    compute_mean_gradient,
    compute_variance_gradient,
    apply_mean_update,
    apply_variance_update,
    update_baseline
)
from ..utils.typing import Action, TrialResult, LearningHistory


@dataclass
class TrainerConfig:
    """
    Configuration for the training loop.
    
    Attributes:
        learning_rate_mean: Learning rate for mean updates.
        learning_rate_var: Learning rate for log-variance updates.
        ppo_epsilon: PPO constraint parameter.
        baseline_beta: Smoothing factor for baseline.
        seed: Random seed.
    """
    learning_rate_mean: float = 0.1
    learning_rate_var: float = 0.1
    ppo_epsilon: float = 0.1
    baseline_beta: float = 0.95
    seed: int = 42


class BaseTrainer(ABC):
    """
    Abstract base trainer class.
    
    Defines the interface for training controllers that orchestrate
    the policy-gradient learning loop.
    """
    
    @abstractmethod
    def train(self, 
              n_trials: int,
              action_sampler: Callable[[GaussianPolicy], Tuple[Action, Dict]],
              reward_computer: Callable[[Action, Dict], float],
              log_interval: int = 100) -> LearningHistory:
        """Execute training for specified number of trials."""
        pass
    
    @abstractmethod
    def get_policy_state(self) -> PolicyState:
        """Return current policy state."""
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """Reset trainer state."""
        pass


class PolicyGradientTrainer(BaseTrainer):
    """
    Training controller for policy-gradient learning.
    
    Implements the complete training loop from the paper:
    1. Sample action from policy distribution
    2. Execute action and receive reward
    3. Compute RPE = Reward - Baseline
    4. Update policy parameters via gradient ascent
    5. Update baseline estimate
    
    The trainer uses PPO-style constraints to prevent instability.
    """
    
    def __init__(self,
                 policy: GaussianPolicy,
                 config: TrainerConfig = None):
        """
        Initialize trainer.
        
        Args:
            policy: GaussianPolicy instance.
            config: Training configuration.
        """
        self.policy = policy
        self.config = config or TrainerConfig()
        self._baseline: Optional[RunningBaseline] = None
        self._state_history: List[PolicyState] = []
        self._log_history: List[Dict] = []
        self._n_step = 0
    
    def _get_baseline(self) -> RunningBaseline:
        """Get or create baseline tracker."""
        if self._baseline is None:
            self._baseline = RunningBaseline(alpha=self.config.baseline_beta)
        return self._baseline
    
    def train(self,
              n_trials: int,
              action_sampler: Callable[[GaussianPolicy], Tuple[Action, Dict]],
              reward_computer: Callable[[Action, Dict], float],
              log_interval: int = 100) -> LearningHistory:
        """
        Execute training loop for specified number of trials.
        
        Args:
            n_trials: Total number of trials to run.
            action_sampler: Function to sample and compute log_probs.
            reward_computer: Function to compute reward for an action.
            log_interval: Frequency of logging updates.
            
        Returns:
            LearningHistory with complete training record.
        """
        self.reset()
        history = LearningHistory()
        
        for i in range(n_trials):
            # 1. Sample action from policy
            action, log_prob = action_sampler(self.policy)
            
            # 2. Compute reward
            reward = reward_computer(action, {})
            
            # 3. Get baseline and compute RPE
            baseline = self._get_baseline().current
            rpe = reward - baseline
            
            # 4. Compute gradients from paper Eq. (2-5)
            mean_gradient, _ = self.policy.compute_gradient_mean(
                action.values, log_prob, reward, baseline
            )
            var_gradient = self.policy.compute_gradient_variance(
                action.values, log_prob, reward, baseline
            )
            
            # 5. Compute rotation gradient (2D tasks)
            rotation_gradient = 0.0
            if self.policy._requires_rotation:
                rotation_gradient = self.policy.compute_gradient_rotation(
                    action.values, log_prob, reward, baseline
                )
            
            # 6. Update policy mean using PPO-constrained update
            mean_update = self.policy.update_mean(mean_gradient, reward, baseline)
            
            # 7. Update policy variance using stable update
            var_update = self.policy.update_variance(var_gradient, reward, baseline)
            
            # 8. Update rotation (2D)
            if self.policy._requires_rotation:
                rotation = self.policy.update_rotation(rotation_gradient, reward, baseline)
            
            # 9. Update baseline estimate
            new_baseline = self._get_baseline().update(reward)
            
            # 10. Log history
            trial_result = TrialResult(
                action=action,
                reward=reward,
                state=None
            )
            policy_state = PolicyState(
                mean=mean_update,
                log_var=var_update,
                rotation=rotation if self.policy._requires_rotation else None
            )
            history.append(trial_result, policy_state, new_baseline)
            
            self._n_step = i + 1
            
            # 11. Log periodically
            if (i + 1) % log_interval == 0 or i == 0:
                self._log_history.append({
                    'trial': i + 1,
                    'reward': float(reward),
                    'rpe': float(rpe),
                    'mean': float(mean_update.mean()) if hasattr(mean_update, 'mean') else mean_update[0],
                    'baseline': float(new_baseline)
                })
            
            # 12. Update policy parameters
            self.policy.mean = mean_update
            self.policy.log_var = var_update
            if self.policy._requires_rotation:
                self.policy.rotation = rotation
        
        return history
    
    def get_policy_state(self) -> PolicyState:
        """Return current policy state."""
        return self.policy.get_state()
    
    def get_recent_log(self, n: int = 10) -> List[Dict]:
        """Get recent log entries."""
        return self._log_history[-n:]
    
    def reset(self) -> None:
        """Reset trainer state."""
        self._baseline = None
        self._state_history = []
        self._log_history = []
        self._n_step = 0
    
    def state_dict(self) -> Dict:
        """Get serializable trainer state."""
        return {
            'n_trials_completed': self._n_step,
            'baseline_current': self._baseline.current if self._baseline else 0.0,
            'policy_state': self.get_policy_state()
        }
    
    def load_state_dict(self, state: Dict) -> None:
        """Load saved trainer state."""
        self._n_step = state.get('n_trials_completed', 0)
        if self._baseline:
            self._baseline.current = state.get('baseline_current', 0.0)


@dataclass
class TrainingResult:
    """
    Container for complete training results.
    
    Attributes:
        history: LearningHistory with all trial data.
        final_policy_state: Final policy parameter values.
        summary_stats: Computed summary statistics.
        success_rate: Overall task completion rate.
    """
    history: LearningHistory
    final_policy_state: PolicyState
    summary_stats: Dict
    final_reward: float
    converged: bool
    
    def to_dict(self) -> Dict:
        """Convert to serializable dictionary."""
        return {
            'history': {
                'total_trials': len(self.history.trials),
                'rewards': [r for r in self.history.get_rewards()],
                'means': [m.tolist() for m in self.history.means],
                'variances': [v.tolist() for v in self.history.variances]
            },
            'final_policy_state': {
                'mean': self.final_policy_state.mean.tolist(),
                'log_var': self.final_policy_state.log_var.tolist(),
                'rotation': self.final_policy_state.rotation
            },
            'summary_stats': self.summary_stats,
            'final_reward': self.final_reward,
            'converged': self.converged
        }
    
    def __repr__(self) -> str:
        return f"TrainingResult(final_reward={self.final_reward:.3f}, converged={self.converged})"


def train_policy_gradient(
    policy: GaussianPolicy,
    n_trials: int,
    task_executor: Callable[[GaussianPolicy], Tuple[Action, float]],
    baseline_beta: float = 0.95,
    ppo_epsilon: float = 0.1,
    log_interval: int = 100,
) -> TrainingResult:
    """
    Convenience function to run full training loop.
    
    Args:
        policy: GaussianPolicy to train.
        n_trials: Number of trials.
        task_executor: Function that returns (action, reward) for current policy.
                       Takes policy as argument to sample actions.
        baseline_beta: RPE baseline smoothing factor.
        ppo_epsilon: PPO constraint parameter.
        log_interval: Logging frequency.
        
    Returns:
        TrainingResult with complete training record.
    """
    # Create trainer with appropriate config
    config = TrainerConfig(
        learning_rate_mean=policy.learning_rate_mean,
        learning_rate_var=policy.learning_rate_var,
        ppo_epsilon=ppo_epsilon,
        baseline_beta=baseline_beta
    )
    
    trainer = PolicyGradientTrainer(policy, config)
    
    # Create action sampler
    def sampler(p: GaussianPolicy) -> Tuple[Action, float]:
        actions, log_probs = p.sample(n_samples=1)
        return Action(values=actions[0]), float(log_probs[0])
    
    # Create reward computer (wrapper for task_executor)
    def reward_computer(action: Action, metadata: Dict) -> float:
        return task_executor(policy)[1]
    
    # Run training
    history = trainer.train(n_trials, sampler, reward_computer, log_interval)
    
    # Create result
    final_state = trainer.get_policy_state()
    summary = history.get_summary()
    
    return TrainingResult(
        history=history,
        final_policy_state=final_state,
        summary_stats=summary,
        final_reward=history.get_rewards()[-1] if len(history.trials) > 0 else 0.0,
        converged=history.compute_convergence()
    )

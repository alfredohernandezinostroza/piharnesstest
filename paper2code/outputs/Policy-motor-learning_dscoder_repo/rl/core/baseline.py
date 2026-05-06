## rl/core/baseline.py
import logging
from typing import Optional

# Configure logging for the module
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RewardBaseline:
    """
    Reward Baseline Manager Class
    
    Implements the running average of rewards (baseline) used for reward prediction error
    (RPE) calculation in policy-gradient reinforcement learning.
    
    The baseline reduces the variance of gradient estimates by centering the reward signal.
    It is updated trial-by-trial using an exponential moving average (EMA) with parameter beta.
    
    Based on the algorithm described in the paper:
    r̄_{i+1} = (1 - β) r̄_i + β r(s_i, a_i)
    with β = 0.95 as per config.yaml training.baseline_beta.
    
    This class tracks the baseline value across trials, allowing the policy gradient 
    mechanism to compute RPE = reward - baseline.
    
    Args:
        beta: Float smoothing factor for the exponential moving average. 
              Default matches training.baseline_beta in config.yaml (0.95).
              Formula: new = (1 - beta) * old + beta * reward.
        init_value: Float initial baseline value for reset functionality.
                    Default is 0.0.
                    
    Attributes:
        _beta: Float parameter controlling update rate.
        _init_value: Float value the baseline resets to.
        _current_baseline: Float current estimate of the baseline reward.
    """
    
    def __init__(self, beta: float = 0.95, init_value: float = 0.0) -> None:
        """
        Initialize the reward baseline manager.
        
        Sets the update rate and initial state according to the configuration 
        defined in config.yaml training.baseline_beta (default 0.95).
        
        Args:
            beta: Float rate of update (0 < beta <= 1).
            init_value: Float initial baseline value.
        """
        # Type validation with default values matching config.yaml
        self._beta = float(beta)
        self._init_value = float(init_value)
        self._current_baseline = float(init_value)
        self._initialized = False
        
        logger.info(
            f"RewardBaseline initialized with beta={self._beta}, "
            f"init_value={self._init_value}"
        )
        
    def update(self, reward: float) -> float:
        """
        Update the baseline value with a new reward observation.
        
        Implements the exponential moving average update rule:
        r̄_{i+1} = (1 - β) r̄_i + β r(s_i, a_i)
        
        Args:
            reward: Float value representing the reward received from the current trial.
                    Expected to be a scalar.
                    
        Returns:
            float: The updated baseline value r̄_{i+1} as a scalar float.
        """
        # Ensure float precision
        reward = float(reward)
        
        # Exponential moving average update
        # r̄_{i+1} = (1 - β) * r̄_i + β * reward_i
        updated_baseline = (1.0 - self._beta) * self._current_baseline + \
                           self._beta * reward
        
        # Clamp to prevent drift from extreme values if necessary, 
        # though theoretically EMA converges.
        # In RL baselines, keeping track of the mean helps reduce variance.
        # We trust the numerical stability with beta=0.95.
        
        self._current_baseline = updated_baseline
        self._initialized = True
        
        logger.debug(
            f"RewardBaseline updated: reward={reward}, "
            f"baseline={updated_baseline:.6f}"
        )
        
        return updated_baseline
        
    def get_baseline(self) -> float:
        """
        Retrieve the current baseline value.
        
        Used by the policy training loop to compute the Reward Prediction Error (RPE).
        RPE = Reward - Baseline.
        
        Returns:
            float: Current estimate of the baseline reward r̄_i.
        """
        return float(self._current_baseline)
        
    def reset(self) -> None:
        """
        Reset the baseline to its initial value.
        
        Called at the start of a new experiment or task to clear accumulated history.
        Restores the baseline to the value set in `__init__` (init_value).
        
        Returns:
            None.
        """
        self._current_baseline = self._init_value
        self._initialized = False
        
        logger.info(
            f"RewardBaseline reset to initial value: {self._init_value}"
        )

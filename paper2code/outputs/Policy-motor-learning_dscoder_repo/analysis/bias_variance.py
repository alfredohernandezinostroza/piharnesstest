## analysis/bias_variance.py
import torch
import logging
import numpy as np
from typing import List, Tuple, Dict, Optional, Any
from ..utils.helpers import safe_float

# Configure logging for the module
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BiasVarianceAnalysis:
    """
    Bias-Variance Analysis Class

    Implements the decomposition of total error into bias and variance components 
    as described in the paper "Policy-Gradient RL as a General Theory of Practice-Based Motor Skill Learning".

    This analysis characterizes the progression of learning by decomposing the 
    total variance of performance errors into two components:
    1. Bias Component: Squared average deviation from the target (representing systematic error).
    2. Variance Component: Variability of movements around the mean error (representing motor noise).

    This aligns with the methodology described in the Section 'Applica7on to a "de novo" cursor control task',
    where performance is analyzed to show that practice-based improvement is largely driven by 
    reductions in variability (Variance) rather than systematic shifts (Bias).

    Based on paper methodology:
    - Bias = ||mean(error_vecs)||^2
    - Variance = mean(||error_vecs - mean(error_vecs)||^2)
    
    Data Requirements:
    - trials: List of trials where each trial tuple (tensor, float_val_1, float_val_2) contains the data.
    - The Tensor element is expected to contain the error vectors (angular or endpoint errors) 
      for calculation, as target information is required to compute error but is typically pre-computed 
      or implicit in the provided data for the analysis phase.
    """

    def __init__(self, trials: List[Tuple[torch.Tensor, float, float]]) -> None:
        """
        Initialize the Bias-Variance analyzer.

        Validates input data structure and prepares for decomposition calculations.
        
        Args:
            trials (List[Tuple[torch.Tensor, float, float]]): 
                List of trial data points.
                Expected format: (error_vector_tensor, metric_1, metric_2)
                - The Tensor contains action or error data from which bias/variance is derived.
                  For the cursor control task analyzed in the paper, this typically represents 
                  the deviation vector or the action vector used to compute error.
                  
        Raises:
            ValueError: If trials list is empty or invalid.
        """
        self.trials: List[Tuple[torch.Tensor, float, float]] = []
        self.has_traces: bool = False
        
        # Basic validation
        if not isinstance(trials, list):
            raise ValueError("Trials must be a list of tuples.")
            
        if len(trials) == 0:
            logger.warning("BiasVarianceAnalysis initialized with empty trials list.")
            return

        # Store trials
        for item in trials:
            if not isinstance(item, tuple) or len(item) != 3:
                raise ValueError("Each trial must be a tuple of (Tensor, float, float).")
            # Ensure Tensor is on CPU or consistent device
            try:
                tensor_val = item[0]
                if isinstance(tensor_val, torch.Tensor):
                    # Clone to prevent in-place modification
                    self.trials.append((tensor_val.detach().clone(), float(item[1]), float(item[2])))
                else:
                    raise ValueError("Element 0 of trial must be a torch.Tensor.")
            except Exception as e:
                logger.error(f"Invalid trial item: {item}, error: {e}")
                raise ValueError(f"Trial item {item} is invalid: {e}")

        self.has_traces = True
        logger.info(f"BiasVarianceAnalysis initialized with {len(self.trials)} trials.")

    def compute_bias(self) -> float:
        """
        Compute the Bias component of the error decomposition.

        Calculates the squared magnitude of the mean error vector across all trials.
        Represents systematic deviation (e.g., directional bias towards target).

        Formula: Bias = || E[error] ||^2 = || (1/N) * sum(error_i) ||^2

        Returns:
            float: The scalar bias value (non-negative).
        """
        if not self.has_traces or len(self.trials) == 0:
            logger.warning("No trials available to compute bias. Returning 0.0.")
            return 0.0

        # Collect all error vectors
        error_vectors = [t[0] for t in self.trials if isinstance(t[0], torch.Tensor) and t[0].numel() > 0]
        
        if not error_vectors:
            logger.warning("No valid error vectors found to compute bias.")
            return 0.0

        # Stack tensors into a single matrix (n_trials, n_dimensions)
        # Ensure all tensors are on the same device and contiguous
        device = error_vectors[0].device
        try:
            errors_tensor = torch.stack(error_vectors).to(device)
        except RuntimeError:
            # Handle dimension mismatch by returning 0
            return 0.0

        # Compute mean error vector
        mean_error = torch.mean(errors_tensor, dim=0)  # shape: (n_dimensions,)

        # Compute squared norm of the mean error
        # Bias = mean_error^T * mean_error
        bias_value = torch.dot(mean_error, mean_error)
        
        # Convert to float for return
        result = float(bias_value.item())
        
        return result

    def compute_variance(self) -> float:
        """
        Compute the Variance component of the error decomposition.

        Calculates the average squared distance of each error vector from the mean error vector.
        Represents random variability or motor noise.

        Formula: Variance = E[ ||error_i - E[error]||^2 ]

        Returns:
            float: The scalar variance value (non-negative).
        """
        if not self.has_traces or len(self.trials) == 0:
            logger.warning("No trials available to compute variance. Returning 0.0.")
            return 0.0

        # Collect all error vectors
        error_vectors = [t[0] for t in self.trials if isinstance(t[0], torch.Tensor) and t[0].numel() > 0]
        
        if not error_vectors:
            logger.warning("No valid error vectors found to compute variance.")
            return 0.0

        # Stack tensors into a single matrix
        device = error_vectors[0].device
        try:
            errors_tensor = torch.stack(error_vectors).to(device)
        except RuntimeError:
            # Handle dimension mismatch by returning 0
            return 0.0

        # Compute mean
        mean_error = torch.mean(errors_tensor, dim=0)

        # Compute deviations: (errors_tensor - mean_error)
        deviations = errors_tensor - mean_error

        # Compute squared magnitude of deviations
        squared_distances = torch.sum(deviations ** 2, dim=1)  # shape: (n_trials,)

        # Compute mean squared distance
        variance_value = torch.mean(squared_distances)

        # Convert to float for return
        result = float(variance_value.item())
        
        return result

    def decompose(self) -> Dict[str, float]:
        """
        Perform the full Bias-Variance decomposition.

        Computes both Bias and Variance components and returns them in a 
        structured dictionary, consistent with the performance analysis metrics 
        defined in the paper for motor skill learning tasks.

        Returns:
            Dict[str, float]: Dictionary containing:
                - 'bias': float, the computation bias value.
                - 'variance': float, the computation variance value.
                - 'total_error': float, sum of bias + variance.
        """
        bias = self.compute_bias()
        variance = self.compute_variance()
        
        # Total error as sum (Pythagorean sum for vector norm decomposition implies Bias + Var)
        # Mathematically: E[||x||^2] = ||E[x]||^2 + E[||x-E[x]||^2]
        total_error = bias + variance
        
        logger.info(
            f"Decomposition: Bias={bias:.6f}, Variance={variance:.6f}, Total={total_error:.6f}"
        )

        return {
            'bias': safe_float(bias),
            'variance': safe_float(variance),
            'total_error': safe_float(total_error)
        }

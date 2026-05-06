## rl/core/policy.py
import torch
import numpy as np
from typing import Tuple, Dict, Optional, List
from scipy.special import i0
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PolicyGradientPolicy:
    """
    Policy Gradient Policy Class
    
    Implements Gaussian policy for policy-gradient RL learning as described in:
    "Policy-Gradient Reinforcement Learning as a General Theory of Practice-Based Motor Skill Learning"
    
    The policy represents a multivariate Gaussian distribution over actions:
    π(a|s) ∼ N(μ, Σ)
    
    where μ is the policy mean (may be state-dependent) and Σ is the covariance matrix
    parametrized via log-eigenvalues for numerical stability.
    
    Args:
        action_dim: Dimension of the action space (from config.yaml tasks)
        state_dependent: Whether the policy depends on state (for cursor task)
        n_basis_functions: Number of von Mises basis functions (31 for cursor task)
        action_centers: Initial action centers (for arc task equally-spaced points)
        init_variance: Initial variance of policy covariance (from config)
        normalize: Whether to use normalized action coordinates (skittles task)
        task_name: Name of current task to determine learning rates
    """
    
    def __init__(self, action_dim: int, state_dependent: bool = False,
                 n_basis_functions: int = 0, action_centers: Optional[np.ndarray] = None,
                 init_variance: float = 1.0, normalize: bool = False,
                 task_name: str = "general"):
        """
        Initialize the policy gradient policy.
        
        All parameters use strong typing and explicit defaults as per requirements.
        Configuration values are applied where specified by config.yaml or paper.
        """
        self.action_dim = int(action_dim)
        self.state_dependent = bool(state_dependent)
        self.init_variance = float(init_variance)
        self.normalize = bool(normalize)
        self.task_name = str(task_name)
        
        # PPO-like constraint bound (from config.yaml: ppo_epsilon=0.1)
        self.epsilon = 0.1  # PPO-like bound for mean updates
        
        # Learning rates (from config.yaml task-specific values, with defaults)
        if task_name == "skittles":
            self.learning_rate_mean = 0.07
            self.learning_rate_var = 0.07
        elif task_name == "cursor":
            self.learning_rate_mean = 0.1
            self.learning_rate_var = 0.02  # Slower for variance in cursor task
        elif task_name == "arc":
            self.learning_rate_mean = 0.2
            self.learning_rate_var = 0.2
        else:
            self.learning_rate_mean = 0.07
            self.learning_rate_var = 0.07
            
        # Baseline tracking parameters (from config.yaml: baseline_beta=0.95)
        self.beta = 0.95  # For updating running average reward
        
        # State-dependent learning rates
        self._value_learning_rate = self.learning_rate_mean
        self._bias_learning_rate = self.learning_rate_variance = self.learning_rate_var
        
        # Initialize mean parameters based on task configuration
        if state_dependent:
            # Cursor task: mean depends on state via basis functions
            assert n_basis_functions > 0, "Cursor task requires basis functions"
            
            self.n_basis = int(n_basis_functions)
            
            # Initialize weights for basis functions: (action_dim x n_basis)
            # Default initialization from paper: small random values
            self._weights = torch.randn(action_dim, self.n_basis, dtype=torch.float32) * 0.1
            
            # Initialize state-dependent baseline tracking (value function)
            # Separate baseline for each basis function to capture state-dependent value
            self._value_func = torch.zeros(self.n_basis, dtype=torch.float32)
            
        else:
            # Non-state-dependent policy: direct mean specification
            # Task-specific initializations
            
            if action_centers is not None and len(action_centers) == self.action_dim:
                # Use provided initial centers
                init_mean = torch.tensor(action_centers, dtype=torch.float32)
            elif self.action_dim == 12:
                # Arc task: equally-spaced points along arc center (per paper)
                init_mean = torch.linspace(-1, 1, self.action_dim, dtype=torch.float32) * 0.1
            else:
                # Skittles task or other: zeros (normalized coordinates)
                init_mean = torch.zeros(self.action_dim, dtype=torch.float32)
                
            self._mean = init_mean
        
        # Initialize covariance parameters via log-eigenvalues (for numerical stability)
        # Log-eigenvalue parametrization ensures positive definite covariance matrix:
        # Σ = Q * diag(exp(ν_i)) * Q^T where ν = log(eigenvalues)
        # From paper: log-eigenvalue parametrization to ensure valid covariance matrix
        
        # Repeat for each dimension: single log-variance for all dimensions
        self._log_eigenvalues = torch.zeros(self.action_dim, dtype=torch.float32)
        self._log_eigenvalues += torch.log(torch.tensor(float(self.init_variance), dtype=torch.float32))
        
        # Rotation parameter for 2D Skittles task (1 angle for covariance orientation)
        # Per paper: rotation represents covariance orientation between action dimensions
        if self.action_dim == 2 and not state_dependent:
            self._rotation_angle = torch.tensor(0.0, dtype=torch.float32)
        else:
            self._rotation_angle = None
        
        # PPO-like bound for numerical stability
        # From paper: |Δμ| ≤ ε * std_dev where ε = 0.1
        # Ensures updates don't drift too far in single trials
        
    def forward(self, state: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute the mean action for the given state.
        
        Args:
            state: State vector (target angle in radians for cursor task) or None
            
        Returns:
            Mean action (μ) as tensor of shape (action_dim,)
        """
        if self.state_dependent and state is not None:
            # Compute mean via von Mises basis functions
            # From paper: μ(s) = Σ w_i φ_i(s) where φ_i is von Mises
            # φ_i(s) = exp[κ cos(s - c_i)] / (2π I₀(κ))
            
            kappa = 5.0  # Concentration parameter from paper (κ=5 for cursor task)
            n_samples = state.shape[0] if state.dim() > 0 else 1
            state = state.squeeze(0) if state.dim() > 1 else state
            
            # Ensure state is 1D: shape (n,) where n is number of samples
            if state.dim() == 0:
                state = state.reshape(1)
                
            # Compute von Mises basis functions
            # From paper: von Mises with κ=5, 31 basis functions
            basis = torch.zeros(state.shape[0], self.n_basis, dtype=torch.float32)
            
            for i in range(self.n_basis):
                center = 2 * torch.pi * i / self.n_basis
                
                # Von Mises kernel
                kernel = torch.exp(kappa * torch.cos(state - center))
                
                # Normalization: von Mises / (2π I₀(κ)) from scipy.special
                normalization = 2 * torch.pi * i0(kappa)
                basis[:, i] = kernel / normalization
            
            # Compute mean: μ(s) = W · b(s)
            # W is (action_dim x n_basis), b(s) is (n_basis x 1)
            if state.dim() == 1:
                mean = torch.matmul(torch.t(self._weights), basis.t()).t()
            else:
                mean = torch.matmul(torch.t(self._weights), basis.t()).t()
                
            return mean.squeeze(-1)
            
        else:
            # State-independent policy
            return self._mean.clone()
    
    def sample(self, n_samples: int = 1, state: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample actions from the policy and compute their log probabilities.
        
        For policy-gradient estimation, we need both action samples and their
        log-probabilities to compute policy gradient updates.
        
        Args:
            n_samples: Number of samples to generate (from paper: n=1 for online updates)
            state: Optional state for state-dependent policy (cursor task)
            
        Returns:
            Tuple of (actions, log_probs):
                - actions: Tensor of shape (n_samples, action_dim)
                - log_probs: Tensor of shape (n_samples, action_dim) log-probabilities
        """
        # Ensure n_samples is at least 1
        n_samples = max(1, int(n_samples))
        
        # Compute mean action
        if self.state_dependent and state is not None:
            mean = self.forward(state)
            # Ensure proper shape for sampling
            if mean.dim() == 1:
                mean = mean.unsqueeze(0).expand(n_samples, -1)
            else:
                mean = mean.unsqueeze(0).expand(n_samples, -1)
        else:
            # Repeat mean for n_samples
            mean = self._mean.unsqueeze(0).expand(n_samples, -1)
        
        # Compute covariance from log-eigenvalues
        # Σ = diag(exp(log_eigenvalues))
        # For numerical stability, parameterize covariance via log-eigenvalues
        log_var = self._log_eigenvalues.unsqueeze(0).expand(n_samples, self.action_dim)
        
        # Convert log-variance to variance: σ^2 = exp(log_eigenvalue)
        variance = torch.exp(log_var)  # (n_samples, action_dim)
        
        # Standard deviation: σ = sqrt(σ^2)
        std = torch.sqrt(variance)  # (n_samples, action_dim)
        
        # Sample from multivariate Gaussian with diagonal covariance
        # Actions are sampled independently across dimensions
        actions = mean + std * torch.randn(n_samples, self.action_dim, device=mean.device)
        
        # Compute log probability for each action
        # Log PDF of multivariate Gaussian: -1/2 [n*log(2π) + log|Σ| + Σ((a_i-μ_i)^2/σ_i^2)]
        
        # log-determinant: log|Σ| = Σ log(σ_i^2) = Σ log_eigenvalues
        log_det = torch.sum(log_var, dim=1)  # (n_samples,)
        
        # Mahalanobis distance: Σ((a_i-μ_i)^2/σ_i^2)
        diff = actions - mean  # (n_samples, action_dim)
        mahalanobis = torch.sum(diff ** 2 / variance, dim=1)  # (n_samples,)
        
        # Normalizing constant: n_samples * action_dim * log(2π)
        normalizing_const = n_samples * self.action_dim * torch.log(torch.tensor(2 * torch.pi, dtype=torch.float32, device=mean.device))
        
        # Log probability (negative)
        log_prob = -0.5 * (log_det + mahalanobis)
        
        # For single sample, return as 1D tensor
        if log_prob.dim() == 0:
            log_prob = log_prob.unsqueeze(0)
        
        # Clamp log_prob to avoid numerical overflow issues during gradient computation
        log_prob = torch.clamp(log_prob, -100, 0)
        
        return actions, log_prob.squeeze(-1) if log_prob.dim() == 2 else log_prob
    
    def get_parameters(self) -> Dict[str, torch.Tensor]:
        """
        Get all learnable policy parameters.
        
        Returns a dictionary with parameter names mapped to tensors.
        This is used for logging and analysis, separate from the update mechanism.
        
        Returns:
            Dictionary mapping parameter names to tensor copies:
            - 'mean': current mean parameters (μ)
            - 'log_eigenvalues': covariance parameters (log-eigenvalues of Σ)
            - 'weights': basis function weights (state-dependent only)
            - 'value_func': state-value function parameters (cursor task)
            - 'rotation': covariance rotation angle (2D tasks only)
        """
        params = {
            'mean': self._mean.clone().detach(),
            'log_eigenvalues': self._log_eigenvalues.clone().detach(),
        }
        
        if self.state_dependent:
            params['weights'] = self._weights.clone().detach()
            params['value_func'] = self._value_func.clone().detach()
            
        if self._rotation_angle is not None:
            params['rotation'] = self._rotation_angle.clone().detach()
            
        return params
    
    def update(self, params: Dict[str, torch.Tensor]) -> None:
        """
        Update policy parameters based on policy gradient updates.
        
        Implements the core policy gradient update rules from the paper:
        - For mean: μ_{i+1} = μ_i + α Σ^{-1} (a_i - μ_i) RPE
        - For covariance: ν_{i+1} = ν_i + α (a_i - μ_i)^2 RPE (log-eigenvalues)
        - For rotation (2D): θ_{i+1} = θ_i + α Q^T z_i z_i^T Λ^{-1} Q RPE
        - PPO-like constraint: |Δμ| ≤ ε * std_dev
        
        Args:
            params: Dictionary of gradient-like updates from training loop:
                - 'gradient': Mean gradient (shape: action_dim,)
                - 'var_gradient': Variance gradient (shape: action_dim,)
                - 'weights_gradient': Weight gradient for basis functions (state-dependent)
                - 'value_gradient': Value function gradient (cursor task)
                - 'rotation_gradient': Rotation gradient (2D tasks, scalar)
                - 'learning_rate_mean': Override for mean learning rate
                - 'learning_rate_var': Override for variance learning rate
        """
        # Extract required update values
        gradient = params.get('gradient', torch.zeros_like(self._mean))
        learning_rate_mean = params.get('learning_rate_mean', self.learning_rate_mean)
        
        # PPO-like constraint for stability: |Δμ| ≤ ε * std_dev
        # From paper and config: ε = 0.1
        std_dev = torch.exp(self._log_eigenvalues / 2)
        max_update = self.epsilon * std_dev * torch.sqrt(torch.tensor(self.action_dim, dtype=torch.float32, device=self._mean.device))
        
        # Apply constrained update to mean
        # Clamp gradient magnitude to max_update
        gradient_magnitude = torch.norm(gradient)
        if gradient_magnitude > max_update[0]:
            gradient = (max_update * gradient / gradient_magnitude)
        
        # Ensure non-overflowing update
        gradient = torch.clamp(gradient, -max_update[0], max_update[0])
        self._mean = self._mean + learning_rate_mean * gradient
        
        # Update variance parameters
        var_gradient = params.get('var_gradient', torch.zeros_like(self._log_eigenvalues))
        var_learning_rate = params.get('learning_rate_var', self.learning_rate_var)
        
        # Ensure positivity through log-space parameterization
        # Update log-eigenvalues directly
        self._log_eigenvalues = self._log_eigenvalues + var_learning_rate * var_gradient
        
        # Clamp to numerical stability bounds: ν ∈ [-10, 10]
        self._log_eigenvalues = torch.clamp(self._log_eigenvalues, -10, 10)
        
        # Update rotation parameter for 2D Skittles task
        if self._rotation_angle is not None:
            rotation_gradient = params.get('rotation_gradient', 0.0)
            rot_learning_rate = params.get('learning_rate_var', self.learning_rate_var)
            
            self._rotation_angle = torch.tensor(rotation_gradient * rot_learning_rate, 
                                                dtype=torch.float32, 
                                                device=self._rotation_angle.device)
        
        # Update state-dependent parameters (cursor task)
        if self.state_dependent:
            # Update basis function weights
            if 'weights_gradient' in params:
                self._weights = self._weights + learning_rate_mean * params['weights_gradient']
            
            # Update value function for state-dependent baseline
            if 'value_gradient' in params:
                self._value_func = self._value_func + learning_rate_mean * params['value_gradient']
    
    def update_mean_gradient(self, actions: torch.Tensor, log_probs: torch.Tensor,
                            reward_preds: torch.Tensor) -> None:
        """
        Compute and apply mean gradient update from policy gradient theorem.
        
        Policy Gradient Theorem (from paper Eq. 2):
        ∇θ E[r] = E[r(a_i) ∇θ log π(a_i|θ)]
        With baseline: ∇θ E[r] = E[(r(a_i) - r̄) ∇θ log π(a_i|θ)]
        
        For Gaussian policy with mean μ:
        ∇_μ log π(a) = Σ^{-1}(a - μ)
        Update: μ_{i+1} = μ_i + α Σ^{-1}(a_i - μ_i) RPE
        
        Args:
            actions: Tensor of shape (n_samples, action_dim) sampled actions
            log_probs: Tensor of shape (n_samples,) log-probability of actions
            reward_preds: Tensor of shape (n_samples,) reward prediction values
        """
        # Compute RPE (Reward Prediction Error): r(a_i) - r̄
        # From paper: baseline subtraction reduces variance of gradient estimate
        rmean = torch.mean(reward_preds)
        rpe = reward_preds - rmean
        
        # Compute policy gradient for mean
        # For Gaussian policy: ∇_μ log π = Σ^{-1}(a - μ)
        # Using log-eigenvalue parameterization: Σ = diag(exp(log_eigenvalues))
        # Σ^{-1} = diag(exp(-log_eigenvalues)) = diag(1/variance)
        
        log_var = self._log_eigenvalues.unsqueeze(0)  # (1, action_dim)
        inv_var = torch.exp(-log_var)  # (1, action_dim): 1/variance
        
        # Compute gradient: Σ^{-1}(a - μ) RPE
        diff = (actions.unsqueeze(0) - self._mean.unsqueeze(0)).unsqueeze(0)  # (n_samples, action_dim, 1)
        inv_var = inv_var.unsqueeze(0).unsqueeze(-1)  # (1, action_dim, 1)
        
        # Gradient with respect to mean: Σ^{-1}(a - μ) * RPE
        mean_gradient = inv_var.squeeze(-1) * diff.squeeze(-1) * rpe.unsqueeze(-1)  # (1, action_dim, n_samples)
        
        # Average over samples to get mean gradient (shape: action_dim)
        mean_gradient = torch.mean(mean_gradient, dim=2)  # (1, action_dim)
        
        # Apply PPO-like constraint for stability
        # From paper and config: |Δμ| ≤ ε * std_dev where ε = 0.1
        std_dev = torch.exp(self._log_eigenvalues / 2)
        max_update = self.epsilon * std_dev * torch.sqrt(torch.tensor(self.action_dim, dtype=torch.float32, device=self._mean.device))
        
        mean_gradient = torch.clamp(mean_gradient, -max_update, max_update)
        
        # Apply update with learning rate
        self._mean = self._mean + self.learning_rate_mean * mean_gradient
    
    def update_variance_gradient(self, actions: torch.Tensor, log_probs: torch.Tensor,
                               reward_preds: torch.Tensor) -> None:
        """
        Compute and apply variance gradient update from policy gradient theorem.
        
        For log-eigenvalue parameterization of covariance matrix:
        ν_i = log(σ_i^2) where σ_i are eigenvalues of Σ
        ∇_ν_i log π = 1/2[(a_i - μ_i)² σ_i^{-2} - 1]
        Update: ν_{i+1} = ν_i + α ∇_ν_i log π · RPE
        
        Args:
            actions: Tensor of shape (n_samples, action_dim) sampled actions
            log_probs: Tensor of shape (n_samples,) log-probability of actions
            reward_preds: Tensor of shape (n_samples,) reward value predictions
        """
        # Compute RPE (Reward Prediction Error)
        rmean = torch.mean(reward_preds)
        rpe = reward_preds - rmean
        
        # For variance parameters: ∇_ν log π (where ν = log σ^2)
        # Log-likelihood gradient w.r.t. ν = log(σ^2):
        # ∇_ν log π = 1/2 [ (a - μ)² σ^{-2} - 1 ]
        
        # Get current variance from log-eigenvalues
        log_var = self._log_eigenvalues.unsqueeze(0)  # (1, action_dim)
        inv_var = torch.exp(-log_var)  # (1, action_dim)
        
        # Compute squared deviations
        diff = actions - self._mean.unsqueeze(0)  # (n_samples, action_dim)
        squared_diff = diff ** 2  # (n_samples, action_dim)
        
        # Policy gradient: 1/2 [(a - μ)² σ^{-2} - 1]
        var_gradient = 0.5 * (squared_diff * inv_var - 1)  # (n_samples, action_dim)
        
        # Average over samples, weighted by RPE
        var_gradient_mean = torch.mean(var_gradient * rpe.unsqueeze(-1), dim=0)  # (action_dim,)
        
        # Update log-eigenvalues directly (numerically stable)
        self._log_eigenvalues = self._log_eigenvalues + self.learning_rate_var * var_gradient_mean
        
        # Clamping to numerical stability bounds: ν ∈ [-10, 10]
        self._log_eigenvalues = torch.clamp(self._log_eigenvalues, -10, 10)
    
    def reset(self, init_mean: Optional[torch.Tensor] = None,
              init_variance: Optional[float] = None) -> None:
        """
        Reset policy to initial state with customizable initialization.
        
        Args:
            init_mean: Custom initial mean (default: task-specific pattern or zeros)
            init_variance: Custom initial variance (default: from __init__)
        """
        if init_mean is not None:
            self._mean = torch.tensor(init_mean, dtype=torch.float32)
        elif self.action_dim == 12:  # Arc task pattern
            self._mean = torch.linspace(-1, 1, self.action_dim, dtype=torch.float32) * 0.1
        else:  # Skittles task or general case
            self._mean = torch.zeros(self.action_dim, dtype=torch.float32)
            
        if init_variance is not None:
            self._log_eigenvalues = torch.ones(self.action_dim, dtype=torch.float32) * torch.log(torch.tensor(init_variance, dtype=torch.float32))
        else:
            self._log_eigenvalues = torch.log(torch.tensor(self.init_variance, dtype=torch.float32))
            
        if self.state_dependent:
            self._weights = torch.randn(self._weights.shape, dtype=torch.float32) * 0.1
            self._value_func = torch.zeros(self._value_func.shape, dtype=torch.float32)
            
        if self._rotation_angle is not None:
            self._rotation_angle = torch.tensor(0.0, dtype=torch.float32)

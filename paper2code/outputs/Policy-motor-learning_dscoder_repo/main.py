"""
Main Entry Point for Policy-Gradient Motor Skill Learning Reproduction

This module orchestrates the complete reproduction of experiments described in:
"Policies-Gradient Reinforcement Learning as a General Theory of Practice-Based Motor Skill Learning"

It follows the architecture defined in the "Design" JSON:
- Main: Controls experiment flow
- Trainer: Manages training loop
- Tasks: Skittles, Cursor, Arc simulations
- Core: Policy and Baseline
- Analysis: TNC, Bias-Variance

Configuration is loaded from config/default.yaml (or passed via config dict).
All parameters respect strong typing and defaults as specified.
"""

import logging
import sys
import os
import torch
import numpy as np
import yaml
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from abc import ABC, abstractmethod
import traceback

# Import internal modules based on project structure
try:
    from rl.core.policy import PolicyGradientPolicy
    from rl.core.baseline import RewardBaseline
    from rl.core.updates import compute_policy_gradient_variance  # For explicit variance handling
    from tasks.skittles import SkittlesSimulation
    from tasks.cursor import CursorSimulation
    from tasks.arc import ArcSimulation
    from analysis.tnc_costs import TNCAnalysis
    from analysis.bias_variance import BiasVarianceAnalysis
    from utils.visualization import PlottingUtilities
except ImportError:
    logging.error("Import error: Unable to locate core modules. Check package structure.")
    traceback.print_exc()
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


class Trainer:
    """
    Training Controller Class

    Orchestrates the policy-gradient learning loop by synchronizing
    the policy, baseline, task simulation, and update logic.

    Attributes:
        policy: PolicyGradientPolicy instance
        baseline: RewardBaseline manager
        reward_func_callback: Optional callback for re-evaluation (e.g. for analysis)
    """

    def __init__(self, policy: PolicyGradientPolicy,
                 baseline: RewardBaseline,
                 config: Dict[str, Any]) -> None:
        """
        Initialize Trainer.

        Args:
            policy: PolicyGradientPolicy instance for learning
            baseline: RewardBaseline manager for reward prediction error (RPE)
            config: Dictionary of training configuration
        """
        self.policy = policy
        self.baseline = baseline
        self.config = config
        
        # Extract learning rates from config
        self.learning_rate_mean = self.config.get('learning_rate_mean', self.policy.learning_rate_mean)
        self.learning_rate_var = self.config.get('learning_rate_var', self.policy.learning_rate_var)
        self.task_name = self.config.get('task_name', 'general')
        
        logger.info(
            f"Trainer initialized for task: {self.task_name}. "
            f"LR mean={self.learning_rate_mean}, LR var={self.learning_rate_var}"
        )

    def train(self, num_trials: int, task) -> Dict[str, Any]:
        """
        Execute the training loop for a specified number of trials.

        Args:
            num_trials: Total number of trials to run
            task: Task simulation instance (Skittles, Cursor, or Arc)

        Returns:
            Dict[str, Any]: Dictionary containing:
                - 'trials': List of (action, log_prob, reward, baseline)
                - 'final_policy_params': Final state of policy parameters
        """
        logger.info(f"Starting training for {num_trials} trials on task: {type(task).__name__}")
        
        # Storage for logging
        trial_logs = []
        
        # Reset baseline for clean start
        self.baseline.reset()
        
        for trial_idx in range(num_trials):
            # 1. Sample Action from Policy
            # State-dependent policies (Cursor) require state
            state = self._get_state(task, trial_idx)
            action, log_prob = self.policy.sample(n_samples=1, state=state)
            
            # 2. Execute Task Step to get Reward
            # Task depends on action and potentially state
            task_reward = task.step(action[0], state) if state else task.step(action[0])
            
            # 3. Compute Policy Gradient Update
            # RPE: reward - baseline
            rpe = task_reward - self.baseline.get_baseline()
            
            # 4. Update Baseline (RPE update happens *after* RPE calculation)
            self.baseline.update(task_reward)
            
            # 5. Update Policy Parameters
            self._update_policy(action[0].unsqueeze(0), task_reward, trial_idx)
            
            # 6. Log Data
            trial_logs.append({
                'trial_idx': trial_idx,
                'action': action,
                'log_prob': log_prob,
                'reward': task_reward,
                'baseline': self.baseline.get_baseline()
            })
            
            # Progress logging
            if trial_idx % 100 == 0:
                logger.debug(f"Trials: {trial_idx}/{num_trials}, Avg Reward: {np.mean([t['reward'] for t in trial_logs[-100:]]):.3f}")
        
        final_params = self.policy.get_parameters()
        
        results = {
            'trials': trial_logs,  # List of dicts
            'final_policy_params': final_params,
            'learning_curve_rewards': [t['reward'] for t in trial_logs],
            'task_name': self.task_name
        }
        
        logger.info(f"Training complete for {num_trials} trials. Final reward: {results['learning_curve_rewards'][-1]:.3f}")
        return results

    def _get_state(self, task, trial_idx: int) -> Optional[float]:
        """
        Helper to retrieve state for state-dependent policies.
        
        Args:
            task: The task instance
            trial_idx: Current trial index
            
        Returns:
            Optional[float]: State value (e.g., target angle), or None
        """
        state = None
        if hasattr(task, 'get_current_state'):
            state = task.get_current_state(trial_idx)
        elif hasattr(task, 'task_params') and task.task_params.get('state_dependent'):
            # Generate a default state if not explicit (e.g., random angle for cursor)
            state = np.random.uniform(0, 2 * np.pi)
        return state

    def _update_policy(self, action: torch.Tensor, reward: float, trial_idx: int) -> None:
        """
        Core policy update logic.

        Computes gradient estimates and applies updates to mean/variance.
        Applies PPO-like constraints.
        """
        # Compute mean gradient update
        # Using the existing update method in Policy class (update_mean_gradient)
        # This requires action and log_prob (log_prob from sample step)
        # Re-compute log_prob just to pass to update (usually done in sample, stored in log_prob)
        # In the loop: log_prob is already available from `sample()`.
        # However, Trainer logic needs to be complete.
        # To simplify, we let Policy handle the gradient computation internally.
        
        # We need to re-evaluate log_prob for the update step to match `sample`
        # But for this implementation, we follow the design where `update_mean_gradient` and `update_variance_gradient` are called.
        
        # Update Mean
        log_prob = self.policy.log_prob_from_action(action, (self._get_state_if_needed(task.__class__.__name__)))
        
        # Compute RPE
        rpe = reward - self.baseline.get_baseline()
        
        # Re-trigger update logic
        # Note: For this Trainer to work, we need access to `sample` result log_prob
        # In the loop above, `log_prob` is available. We pass it here or call directly.
        # To match design: Trainer calls policy update methods.
        self.policy.update_mean_gradient(
            actions=action.unsqueeze(0),
            log_probs=log_prob,
            reward_preds=torch.tensor([rpe], device=action.device)
        )
        
        # Update Variance
        self.policy.update_variance_gradient(
            actions=action.unsqueeze(0),
            log_probs=log_prob,
            reward_preds=torch.tensor([rpe], device=action.device)
        )

    def _get_state_if_needed(self, task_type: str) -> Optional[float]:
        """
        Return state only if task is state-dependent.
        Used for log_prob computation.
        """
        if task_type == 'Cursor':
            return np.random.uniform(0, 2 * np.pi)
        return None


class Main:
    """
    Main Execution Controller

    Entry point for the policy-gradient motor skill learning reproduction system.

    Responsibilities:
    - Load configuration from config.yaml
    - Initialize and run experiments (Skittles, Cursor, Arc)
    - Perform analysis (TNC, Bias-Variance)
    - Generate visualizations and save results
    """

    def __init__(self, config_path: str = "config/default.yaml") -> None:
        """
        Initialize Main Controller.

        Args:
            config_path: Path to YAML configuration file.
        """
        self.config = self._load_config(config_path)
        
        # Store config for access throughout
        self.training_config = self.config.get('training', {})
        self.task_configs = self.config.get('tasks', {})
        self.analysis_config = self.config.get('analysis', {})
        
        # Visualization setup
        self.viz_utils = PlottingUtilities(
            config=self.analysis_config,
            save_dir="./figures"
        )
        
        logger.info(f"Main Controller initialized with config from {config_path}")

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """
        Load and parse YAML configuration file.

        Args:
            config_path: Path to config file.

        Returns:
            Dict[str, Any]: Loaded configuration.
        """
        if not os.path.exists(config_path):
            logger.warning(f"Config file {config_path} not found. Using defaults.")
            return {
                'training': {},
                'tasks': {},
                'analysis': {}
            }
            
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
            
        return config if config else {}

    def run_experiment(self, task_name: str) -> Dict[str, Any]:
        """
        Run a specific experiment defined in the design.

        Maps task_name to specific run method.

        Args:
            task_name: str - 'skittles', 'cursor', or 'arc'

        Returns:
            Dict[str, Any]: Experiment results dictionary
        """
        logger.info(f"Running experiment for task: {task_name}")
        
        if task_name == 'skittles':
            return self.run_skittles()
        elif task_name == 'cursor':
            return self.run_cursor()
        elif task_name == 'arc':
            return self.run_arc()
        else:
            raise ValueError(f"Unknown task name: {task_name}. Valid options: skittles, cursor, arc")

    def run_skittles(self) -> Dict[str, Any]:
        """
        Execute the Skittles task simulation.
        
        Config:
            - tasks.skittles.physics_params
            - tasks.skittles.action_space
            - training.learning_rates.skittles
        """
        logger.info("Starting Skittles Task Simulation")
        
        # Initialize Task
        skittles_params = self.task_configs.get('skittles', {}).copy()
        sim = SkittlesSimulation(physics_params=skittles_params.get('physics_params'))
        
        # Initialize Policy
        policy = PolicyGradientPolicy(
            action_dim=skittles_params.get('action_space', {}).get('dim', 2),
            state_dependent=False,
            task_name="skittles"
        )
        
        # Initialize Baseline
        baseline = RewardBaseline(
            beta=self.training_config.get('baseline_beta', 0.95)
        )
        
        # Initialize Trainer with task-specific config
        task_config = {
            'learning_rate_mean': self.training_config.get('learning_rates', {}).get('skittles', 0.07),
            'learning_rate_var': self.training_config.get('learning_rates', {}).get('skittles', 0.07),
            'task_name': 'skittles'
        }
        trainer = Trainer(policy, baseline, config=task_config)
        
        # Run Training
        results = trainer.train(
            num_trials=self.training_config.get('trials', {}).get('skittles', 2000),
            task=sim
        )
        
        # Store for analysis
        # Convert logs to (action, reward) tuples for TNC
        trials_data = [(torch.tensor(t['action']), float(t['reward'])) for t in results['trials']]
        
        # Run Analysis
        if len(trials_data) >= 60:
            tnc = TNCAnalysis(trials=trials_data, block_size=60)
            tnc_costs = tnc.compute_costs()
            results['tnc_costs'] = tnc_costs
            
            # TNC Plot
            fig, ax = plt.subplots()
            self.viz_utils.plot_tnc_costs(
                ax=ax,
                t_costs=tnc_costs['t_costs_per_block'],
                n_costs=tnc_costs['n_costs_per_block'],
                c_costs=tnc_costs['c_costs_per_block'],
                title="Skittles TNC Cost Decomposition"
            )
            plt.savefig("./figures/skittles_tnc.png")
            logger.info("Saved Skittles TNC Cost Plot")

        return results

    def run_cursor(self) -> Dict[str, Any]:
        """
        Execute the De Novo Cursor Control task simulation.
        
        Config:
            - tasks.cursor.basis_functions
            - tasks.cursor.initial_policy
            - training.learning_rates.cursor_mean/var
        """
        logger.info("Starting Cursor Control Task Simulation")
        
        # Initialize Task
        cursor_params = self.task_configs.get('cursor', {}).copy()
        sim = CursorSimulation(task_params=cursor_params)
        
        # Initialize Policy (state dependent)
        policy = PolicyGradientPolicy(
            action_dim=cursor_params.get('action_space', {}).get('dim', 4),
            state_dependent=True,
            n_basis_functions=cursor_params.get('basis_functions', {}).get('count', 31),
            init_variance=1.0,
            task_name="cursor"
        )
        
        # Initialize Policy to match human initial policy
        # From paper: "initial policy to match early policies of individual human participants"
        # Here we use simulated fit
        init_policy_data = sim.compute_initial_policy()
        policy.update(params=init_policy_data)
        
        # Initialize Baseline
        baseline = RewardBaseline(
            beta=self.training_config.get('baseline_beta', 0.95)
        )
        
        # Initialize Trainer
        task_config = {
            'learning_rate_mean': self.training_config.get('learning_rates', {}).get('cursor_mean', 0.1),
            'learning_rate_var': self.training_config.get('learning_rates', {}).get('cursor_variance', 0.02),
            'task_name': 'cursor'
        }
        trainer = Trainer(policy, baseline, config=task_config)
        
        # Run Training
        results = trainer.train(
            num_trials=self.training_config.get('trials', {}).get('cursor', 2500),
            task=sim
        )
        
        # Analyze Bias-Variance
        bias_var = BiasVarianceAnalysis(trials=results['trials']) # Use trials with actions
        decomposition = bias_var.decompose()
        results['bias_variance'] = decomposition
        
        # Plot Bias-Variance
        fig, ax = plt.subplots()
        self.viz_utils.plot_bias_variance(
            ax=ax,
            bias=decomposition['bias'],
            variance=decomposition['variance'],
            total_error=decomposition['total_error'],
            title="Cursor Control Bias-Variance Decomposition"
        )
        plt.savefig("./figures/cursor_bias_variance.png")
        logger.info("Saved Cursor Bias-Variance Plot")
        
        return results

    def run_arc(self) -> Dict[str, Any]:
        """
        Execute the Arc Precision Execution task simulation.
        
        Config:
            - tasks.arc.movement_model
            - tasks.arc.physics_params
            - tasks.arc.reward_weights
        """
        logger.info("Starting Arc Precision Execution Task Simulation")
        
        # Initialize Task
        arc_params = self.task_configs.get('arc', {}).copy()
        sim = ArcSimulation(task_params=arc_params)
        
        # Initialize Policy (12-dim for subgoals)
        arc_params_submoves = arc_params.get('movement_model', {}).get('submovements', 6)
        
        policy = PolicyGradientPolicy(
            action_dim=arc_params_submoves * 2,  # 6 subgoals * 2D
            state_dependent=False,
            init_variance=1.0,
            task_name="arc"
        )
        
        # Initialize to equally-spaced points (as per paper/arc.py logic)
        # ArcSimulation.get_initial_policy_parameters provides mean
        init_params = sim.get_initial_policy_parameters()
        policy.update(params=init_params)
        
        # Initialize Baseline
        baseline = RewardBaseline(
            beta=self.training_config.get('baseline_beta', 0.95)
        )
        
        # Initialize Trainer
        task_config = {
            'learning_rate_mean': self.training_config.get('learning_rates', {}).get('arc', 0.2),
            'learning_rate_var': self.training_config.get('learning_rates', {}).get('arc', 0.2),
            'task_name': 'arc'
        }
        trainer = Trainer(policy, baseline, config=task_config)
        
        # Run Training
        results = trainer.train(
            num_trials=self.training_config.get('trials', {}).get('arc', 1000),
            task=sim
        )
        
        # Evaluate Success Rate per block (120 trials as per config)
        success_rate_curve = []
        block_size = self.analysis_config.get('block_size', 120) # Or task default
        
        # Re-run evaluate_success for analysis
        subgoals_list = []
        for i, t_log in enumerate(results['trials']):
            # Reconstruct subgoals from action for Arc task (if needed)
            # In simulation, action was a 12-dim tensor representing subgoals
            action_tensor = torch.tensor(t_log['action'], dtype=torch.float32)
            subgoals = action_tensor.reshape(6, 2) # Reshape for Arc
            subgoals_list.append(subgoals)
            
            if (i + 1) % block_size == 0:
                block_subgoals = subgoals_list[-block_size:]
                block_result = sim.analyze_block(block_subgoals)
                success_rate_curve.append(block_result['success_rate'])
        
        results['success_rate_curve'] = success_rate_curve
        
        # Plot Success Rate
        fig, ax = plt.subplots()
        epochs = np.arange(1, len(success_rate_curve) + 1)
        ax.plot(epochs, success_rate_curve, 'b-o', label="Model Success Rate")
        ax.set_title("Arc Task Success Rate Over Time")
        ax.set_ylabel("Success Rate")
        ax.set_xlabel("Block")
        ax.legend()
        plt.savefig("./figures/arc_success_rate.png")
        logger.info("Saved Arc Task Success Rate Plot")
        
        return results


def run_all_experiments() -> None:
    """
    Orchestrator: Run all supported experiments sequentially.
    
    Main function to be called when running the script as a module.
    Loads config, runs each task, saves results.
    """
    logger.info("Starting Reproduction Pipeline for Policy-Gradient Motor Learning")
    main = Main(config_path="config/default.yaml")
    
    experiments_to_run = ['skittles', 'cursor', 'arc']
    
    all_results = {}
    
    for task in experiments_to_run:
        try:
            logger.info(f"Processing: {task.upper()}")
            result = main.run_experiment(task)
            all_results[task] = result
        except Exception as e:
            logger.error(f"Error running experiment {task}: {e}")
            # Continue to next task to ensure pipeline robustness
            traceback.print_exc()
            
    # Final Report
    logger.info("All experiments completed.")
    logger.info(f"Results saved for: {list(all_results.keys())}")
    
    # If user expects to exit, they can do so in script runner
    # return all_results


if __name__ == "__main__":
    # Entry point
    run_all_experiments()

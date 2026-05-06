"""
Configuration module for Policy-Gradient Motor Skill Learning reproduction.

This module provides Pydantic-based configuration models that ensure type safety
and validation for all experimental parameters. Configuration can be loaded from
YAML files or specified programmatically.

References:
    - Policy Gradient RL Framework: Policy parameter updates via gradient ascent
    - RPE Baseline: Running mean subtraction for variance reduction
    - PPO Constraints: Stability bounds on parameter updates
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
import yaml

from pydantic import BaseModel, Field, validator


class TrainingConfig(BaseModel):
    """
    Global training configuration shared across all tasks.
    
    Attributes:
        baseline_beta: Smoothing factor for running baseline (default: 0.95)
        ppo_epsilon: PPO-style constraint bound (default: 0.1)
        batch_size: Batch size for gradient updates (default: 1 for trial-by-trial)
        learning_rates: Task-specific learning rate configurations
        trials: Number of trials per task
        block_size: Block size for TNC cost analysis
    """
    
    baseline_beta: float = Field(default=0.95, ge=0.0, le=1.0,
                                  description="Smoothing factor for running baseline")
    ppo_epsilon: float = Field(default=0.1, ge=0.0, le=1.0,
                                description="PPO-style constraint bound parameter")
    batch_size: int = Field(default=1, ge=1,
                            description="Batch size for gradient updates")
    learning_rates: Dict[str, float] = Field(
        default_factory=lambda: {"general": 0.1},
        description="Task-specific learning rates"
    )
    trials: Dict[str, int] = Field(
        default_factory=lambda: {"skittles": 2000, "cursor": 2500, "arc": 1000},
        description="Number of trials per task"
    )
    block_size: int = Field(default=60, ge=1,
                            description="Block size for TNC cost analysis")
    
    class Config:
        """Pydantic model configuration."""
        arbitrary_types_allowed = True
        use_enum_values = True
    
    @validator('learning_rates', 'trials')
    def validate_non_negative(cls, v):
        """Ensure all learning rates and trials are non-negative."""
        if any(x <= 0 for x in v.values()):
            raise ValueError("All learning rates and trial counts must be positive")
        return v


class SkittlesConfig(BaseModel):
    """
    Configuration for the Skittles-Toppling throwing task.
    
    The model simulates throwing a ball to topple a skittle.
    Actions: launch velocity and angle.
    Reward: Negative minimum distance to skittle.
    
    Attributes:
        physics_params: Physical parameters of the simulation
        action_space: Dimensionality of action space (always 2)
        policy_params: Initial policy configuration
        normalization: Whether to use normalized action coordinates
    """
    
    physics_params: Dict[str, float] = Field(
        default=dict(
            paddle_length=0.4,      # meters
            ball_mass=0.1,          # kg
            spring_stiffness=1.0,   # N/m
            skittle_offset_x=0.25,  # meters
            skittle_offset_y=1.2    # meters
        ),
        description="Physical parameters of the simulation"
    )
    action_dim: int = Field(default=2, const=True,
                            description="Action dimension (always 2 for skittles)")
    policy_params: Dict[str, Any] = Field(
        default=dict(
            init_variance=1.0,
            normalization=True
        ),
        description="Initial policy configuration"
    )
    
    @property
    def action_dim_default(self) -> int:
        """Return the fixed action dimension for skittles."""
        return 2


class CursorConfig(BaseModel):
    """
    Configuration for the de novo bimanual cursor control task.
    
    Participants control a cursor using left and right hands.
    Actions: [left_x, left_y, right_x, right_y]
    Policy: State-dependent via basis functions (von Mises)
    
    Attributes:
        action_dim: Dimensionality of action space (4)
        basis_functions: Basis function configuration for state-dependent policy
        learnable_variance: Whether to learn variances per dimension
        initial_policy: Whether to initialize from human data
        target_distance: Distance from start position
    """
    
    action_dim: int = Field(default=4, const=True,
                            description="Action dimension (4: left/right x/y)")
    basis_functions: Dict[str, Any] = Field(
        default=dict(
            count=31,
            type="von_mises",
            kappa=5.0
        ),
        description="Configuration of state-dependent basis functions"
    )
    learnable_variance: bool = Field(
        default=True,
        description="Whether individual variances are learned"
    )
    initial_policy: Dict[str, Any] = Field(
        default=dict(
            fit_to_human=False,
            n_init_trials=120,
            ridge_alpha=1.0,
            target_distance=0.12
        ),
        description="Initial policy configuration"
    )
    target_distance: float = Field(default=0.12, gt=0,
                                    description="Distance from start to targets")
    
    @property
    def action_dim_default(self) -> int:
        """Return the fixed action dimension for cursor task."""
        return 4


class ArcConfig(BaseModel):
    """
    Configuration for the arc precision trajectory task.
    
    Participants move cursor through a narrow arc-shaped channel.
    Actions: Sequence of 6 subgoals (12D total)
    Reward: Combination of endpoint accuracy, channel constraint, and smoothness
    
    Attributes:
        submovements: Number of subgoals per trial
        submovement_duration_ms: Duration of each submovement
        total_duration_ms: Total movement duration
        control_horizon_ms: How far ahead policy plans (control horizon)
        physics_params: Physical parameters (inertia, viscosity)
        reward_weights: Weights for different reward components
    """
    
    submovements: int = Field(default=6, ge=1,
                               description="Number of subgoals per movement")
    submovement_duration_ms: int = Field(default=130, gt=0,
                                            description="Duration of each submovement")
    total_duration_ms: int = Field(default=780, gt=0,
                                    description="Total movement duration")
    control_horizon_ms: int = Field(default=280, gt=0,
                                     description="Control planning horizon")
    
    physics_params: Dict[str, float] = Field(
        default=dict(
            inertia=1.0,
            viscosity=0.5
        ),
        description="Physical parameters of movement dynamics"
    )
    
    reward_weights: Dict[str, float] = Field(
        default=dict(
            endpoint_weight=1.0,
            channel_weight=1.0,
            smoothness_weight=1.0
        ),
        description="Weights for different reward components"
    )
    
    action_dim: int = Field(default=12, const=True,
                            description="Action dimension (6 subgoals × 2D)")
    
    @validator('total_duration_ms')
    def check_submovement_duration(cls, v, values):
        """Ensure total duration is consistent with submovements."""
        if 'submovements' in values and v < values['submovements']:
            raise ValueError("Total duration must accommodate all submovements")
        return v
    
    @property
    def action_dim_default(self) -> int:
        """Return the fixed action dimension for arc task."""
        return 12


class AnalysisConfig(BaseModel):
    """
    Configuration for analysis components.
    
    Attributes:
        metrics: List of metrics to compute
        save_plots: Whether to save analysis plots
        tnc_analysis: TNC cost analysis specific settings
        bias_variance_analysis: Bias-variance decomposition settings
    """
    
    metrics: List[str] = Field(
        default=["tnc_costs", "bias_variance"],
        description="List of analysis metrics to compute"
    )
    save_plots: bool = Field(default=True,
                              description="Whether to save analysis plots")
    tnc_analysis: Dict[str, Any] = Field(
        default=dict(
            optimization_method="L-BFGS-B",
            n_blocks_per_task=dict(skittles=60, cursor=120, arc=120)
        ),
        description="TNC analysis configuration"
    )
    bias_variance_analysis: Dict[str, Any] = Field(
        default=dict(
            normalize_angles=True,
            angular_bins=36
        ),
        description="Bias-variance analysis configuration"
    )


class LoggerConfig(BaseModel):
    """
    Configuration for logging setup.
    
    Attributes:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format: Log message format string
        handlers: List of handler types (console, file, both)
    """
    
    level: str = Field(default="INFO")
    format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    handlers: List[str] = Field(default=["console"],
                                 description="Logging handlers to enable")


class ExperimentConfig(BaseModel):
    """
    Main experiment configuration combining all sub-configurations.
    
    This is the primary configuration class used during experiment execution.
    It validates all dependencies and ensures consistent configuration across
    different components.
    
    Attributes:
        training: Global training configuration
        tasks: Task-specific configurations
        analysis: Analysis configuration
        logger: Logging configuration
        seed: Random seed for reproducibility
    """
    
    training: TrainingConfig = Field(
        default_factory=TrainingConfig,
        description="Training hyperparameters"
    )
    skittles: SkittlesConfig = Field(
        default_factory=SkittlesConfig,
        description="Skittles task configuration"
    )
    cursor: CursorConfig = Field(
        default_factory=CursorConfig,
        description="Cursor control task configuration"
    )
    arc: ArcConfig = Field(
        default_factory=ArcConfig,
        description="Arc trajectory task configuration"
    )
    analysis: AnalysisConfig = Field(
        default_factory=AnalysisConfig,
        description="Analysis configuration"
    )
    logger: LoggerConfig = Field(
        default_factory=LoggerConfig,
        description="Logging configuration"
    )
    seed: int = Field(default=42, ge=0,
                      description="Random seed for reproducibility")
    
    class Config:
        """Pydantic model configuration."""
        arbitrary_types_allowed = True
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'ExperimentConfig':
        """
        Load configuration from a YAML file.
        
        Args:
            yaml_path: Path to the YAML configuration file.
            
        Returns:
            Fully initialized ExperimentConfig instance.
            
        Raises:
            FileNotFoundError: If the YAML file doesn't exist.
            ValidationError: If the YAML doesn't conform to the schema.
        """
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        # Merge with defaults for any missing fields
        merged = cls.__config__.json_schema_extra.copy() if hasattr(cls.__config__, 'json_schema_extra') else {}
        merged.update(data or {})
        
        return cls(**merged)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ExperimentConfig':
        """
        Create configuration from a dictionary.
        
        Args:
            data: Dictionary containing configuration parameters.
            
        Returns:
            Fully initialized ExperimentConfig instance.
        """
        return cls(**data)


def load_config(config_path: Optional[str] = None,
                **overrides) -> ExperimentConfig:
    """
    Load experiment configuration from file or create from defaults.
    
    This function provides a convenient entry point for configuration loading,
    allowing both file-based and programmatic configuration specification.
    
    Args:
        config_path: Path to YAML configuration file. If None, uses defaults.
        **overrides: Configuration overrides that take precedence.
        
    Returns:
        Fully validated ExperimentConfig instance.
        
    Example:
        >>> config = load_config("config.yaml", seed=123)
        >>> config = load_config()  # Uses all defaults
    """
    if config_path:
        config = ExperimentConfig.from_yaml(config_path)
    else:
        config = ExperimentConfig()
    
    # Apply overrides if provided
    if overrides:
        config = ExperimentConfig(**{**config.dict(), **overrides})
    
    return config


# Export all public symbols
__all__ = [
    "TrainingConfig",
    "SkittlesConfig",
    "CursorConfig",
    "ArcConfig",
    "AnalysisConfig",
    "LoggerConfig",
    "ExperimentConfig",
    "load_config",
]

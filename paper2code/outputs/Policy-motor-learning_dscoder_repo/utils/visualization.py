"""
Visualization Utilities Module

This module provides plotting utilities for visualizing the results of policy-gradient
reinforcement learning experiments on motor skill learning tasks.

It supports generating plots for:
1. Learning curves (average performance over trials with standard error).
2. TNC-cost decomposition (Translation, Noise-Amplitude, Covariance costs).
3. Bias-Variance decomposition.

All plots use Seaborn and Matplotlib for generation. Styles and paths are controlled via 
the configuration provided during initialization or via default settings from config.yaml.

Author: Research Reproduction System
Date: 2025
"""

import logging
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import numpy as np
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any, Union

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.yaml import YamlConfig

# Configure logging for the module
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PlottingUtilities:
    """
    Plotting Utilities Class
    
    Manages plotting functions and configurations for experiment results.
    Supports custom configuration for styles, save paths, and figure aesthetics
    derived from config.yaml settings.
    
    Attributes:
        fig_size: Tuple[int, int] Default figure size (width, height) in inches.
        dpi: int Resolution for saved figures.
        colors: List[str] Default color scheme for plots.
        save_directory: str Path to save generated figures.
    """
    
    def __init__(self, config: Dict[str, Any], save_dir: str = "./figures") -> None:
        """
        Initialize Plotting Utilities.
        
        Args:
            config: Dictionary of configuration settings (should match config.yaml structure).
            save_dir: str Directory to save plot figures.
        """
        self.config = config if config else {}
        self.save_dir = str(save_dir)
        
        # Extract configuration with defaults, ensuring strong typing
        self.fig_size = self._get_config(config, 'analysis', 'fig_size', (8, 6))
        self.dpi = int(self._get_config(config, 'analysis', 'dpi', 100))
        self.legend_fontsize = int(self._get_config(config, 'analysis', 'legend_fontsize', 10))
        self.plot_fontsize = int(self._get_config(config, 'analysis', 'font_size', 12))
        
        # Color palette
        self._palette = self._get_config(config, 'analysis', 'colors', sns.color_palette("muted").as_hex())
        # Ensure list of strings for matplotlib
        if isinstance(self._palette, sns.color_palette):
            self._palette = [c for c in self._palette]
        
        logger.info(f"PlottingUtilities initialized with fig_size={self.fig_size}, save_dir={self.save_dir}")

    def _get_config(self, config: Dict, key1: str, key2: str, default: Any) -> Any:
        """
        Helper to safely retrieve nested configuration values.
        
        Args:
            config: The configuration dictionary.
            key1: Top-level key (e.g., 'analysis').
            key2: Nested key (e.g., 'fig_size').
            default: Default value if key not found.
            
        Returns:
            Any: Value found in config or default.
        """
        if config is None or key1 not in config:
            return default
        if isinstance(config[key1], dict) and key2 in config[key1]:
            return config[key1][key2]
        return default

    def plot_learning_curve(
        self, 
        ax: plt.Axes, 
        epochs: np.ndarray, 
        errors: np.ndarray, 
        title: str = "Learning Curve", 
        save_path: Optional[str] = None,
        show_legend: bool = True
    ) -> None:
        """
        Plot learning curves showing performance over trials/epochs.
        
        Plots the mean error across trials with shaded regions for standard error or 
        standard deviation, matching the paper's style for Figures 2C, 3C, etc.
        
        Args:
            ax: matplotlib Axes object to plot on.
            epochs: np.ndarray of trial indices or block indices (e.g., 0 to N).
            errors: np.ndarray of shape (N, M) where N=epochs and M=simulations/subjects.
            title: str Title of the plot.
            save_path: Optional[str] Path to save the figure.
            show_legend: bool Whether to show legend.
            
        Raises:
            ValueError: If arrays are incompatible.
        """
        if len(epochs) == 0 or len(errors) == 0:
            logger.warning("plot_learning_curve called with empty data.")
            ax.set_title("No Data")
            return

        # Ensure numpy arrays
        epochs = np.asarray(epochs)
        errors = np.asarray(errors)
        
        # Compute mean and standard error
        mean_error = np.mean(errors, axis=1)  # Shape: (N,)
        
        if errors.shape[1] > 1:
            # Standard Error of Mean (SEM) if multiple trials/subjects
            std_error = np.std(errors, axis=1, ddof=1) / np.sqrt(errors.shape[1])
        else:
            # Fallback if single run
            std_error = np.zeros_like(mean_error)
            std_error[1:] = np.abs(errors[0][0]) * 0.0  # Dummy 0 for plot range
            # Actually, if single run, no error band.
            logger.debug("Single trial detected, using solid line only.")

        # Plot mean
        ax.plot(epochs, mean_error, color=self._palette[0], label="Mean", linewidth=2)
        
        # Shaded region for error
        ax.fill_between(epochs, 
                        mean_error - std_error, 
                        mean_error + std_error, 
                        color=self._palette[0], 
                        alpha=0.3, 
                        label="Standard Error" if show_legend else None)
        
        # Styling
        ax.set_title(title, fontsize=self.plot_fontsize)
        ax.set_xlabel("Epochs / Trials", fontsize=self.plot_fontsize)
        ax.set_ylabel("Absolute Directional Error", fontsize=self.plot_fontsize) # Generic label, adjustable
        
        ax.tick_params(axis='both', which='major', labelsize=self.plot_fontsize - 2)
        
        if show_legend:
            ax.legend(fontsize=self.legend_fontsize)
            
        ax.grid(True, alpha=0.2)
        
        # Save if requested
        if save_path:
            self.save_figure(ax, save_path)
            logger.info(f"Saved plot to {save_path}")

    def plot_tnc_costs(
        self, 
        ax: plt.Axes, 
        t_costs: List[float], 
        n_costs: List[float], 
        c_costs: List[float], 
        title: str = "TNC Cost Decomposition",
        block_labels: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot TNC (Translation, Noise-Amplitude, Covariance) Cost decomposition.
        
        Displays the three cost components stacked or grouped to show relative 
        contributions to performance improvement over time blocks.
        
        Args:
            ax: matplotlib Axes object.
            t_costs: List[float] T-cost values per block.
            n_costs: List[float] N-cost values per block.
            c_costs: List[float] C-cost values per block.
            title: str Plot title.
            block_labels: Optional[List[str]] X-axis labels (e.g. Block 1, Block 2).
            save_path: Optional[str] Save path.
            
        Raises:
            ValueError: If input lists are empty or mismatched length.
        """
        if not t_costs or not n_costs or not c_costs:
            logger.warning("plot_tnc_costs called with empty cost lists.")
            ax.set_title("No Cost Data")
            return
            
        if len(t_costs) != len(n_costs) or len(t_costs) != len(c_costs):
            raise ValueError(f"Mismatched cost list lengths: {len(t_costs)}, {len(n_costs)}, {len(c_costs)}")
            
        n_blocks = len(t_costs)
        x = np.arange(1, n_blocks + 1)
        
        # Stacked bar chart visualization
        # T-cost (Translation), N-cost (Noise Amplitude), C-cost (Covariance)
        # Colors matching the palette
        color_t = self._palette[0]
        color_n = self._palette[1]
        color_c = self._palette[2]
        
        # Prepare bars
        ax.bar(x, t_costs, label="T-Cost", color=color_t, width=0.6)
        ax.bar(x, n_costs, bottom=t_costs, label="N-Cost", color=color_n, width=0.6)
        ax.bar(x, c_costs, bottom=[a+b for a,b in zip(t_costs, n_costs)], label="C-Cost", color=color_c, width=0.6)
        
        # Labels and Title
        ax.set_title(title, fontsize=self.plot_fontsize)
        ax.set_ylabel("Cost (Negative Reward Difference)", fontsize=self.plot_fontsize)
        ax.set_xticks(x)
        if block_labels:
            ax.set_xticklabels(block_labels)
        
        ax.legend(fontsize=self.legend_fontsize)
        ax.tick_params(axis='both', which='major', labelsize=self.plot_fontsize - 2)
        ax.grid(axis='y', alpha=0.2)
        
        # Save if requested
        if save_path:
            self.save_figure(ax, save_path)
            logger.info(f"Saved plot to {save_path}")

    def plot_bias_variance(
        self, 
        ax: plt.Axes, 
        bias: float, 
        variance: float, 
        total_error: float,
        title: str = "Bias-Variance Decomposition",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot Bias-Variance decomposition analysis.
        
        Visualizes the contribution of bias (systematic error) and variance 
        (random error) to total performance error, as analyzed in cursor control tasks.
        
        Args:
            ax: matplotlib Axes object.
            bias: float Bias component value.
            variance: float Variance component value.
            total_error: float Total error value (bias + variance).
            title: str Plot title.
            save_path: Optional[str] Save path.
        """
        x = ['Bias', 'Variance', 'Total']
        y_values = [bias, variance, total_error]
        
        ax.bar(x, y_values, color=[self._palette[0], self._palette[1], self._palette[2]])
        
        # Annotate values
        for i, v in enumerate(y_values):
            ax.text(i, v + max(1, float(bias) * 0.05), f"{v:.2f}", ha='center', va='bottom')
            
        ax.set_title(title, fontsize=self.plot_fontsize)
        ax.set_ylabel("Error Magnitude", fontsize=self.plot_fontsize)
        ax.set_xticks(x)
        ax.tick_params(axis='both', which='major', labelsize=self.plot_fontsize - 2)
        ax.grid(axis='y', alpha=0.2)
        
        if save_path:
            self.save_figure(ax, save_path)
            logger.info(f"Saved plot to {save_path}")

    def save_figure(self, ax: plt.Axes, path: str) -> None:
        """
        Save the current figure axes to disk.
        
        Ensures directory exists and saves in high DPI as per config.
        
        Args:
            ax: matplotlib Axes to save.
            path: str Output file path.
        """
        # Ensure directory exists
        os_dir = Path(path).parent
        if not os_dir.exists():
            try:
                os_dir.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                logger.warning(f"Failed to create directory {os_dir}: {e}")

        # Save
        ax.figure.savefig(path, dpi=self.dpi, bbox_inches='tight', facecolor='white')
        plt.close(ax.figure)

    def clear_axes(self, ax: plt.Axes) -> None:
        """
        Clear the specified axes to prepare for new plotting.
        
        Args:
            ax: matplotlib Axes object.
        """
        ax.set_facecolor('white')
        ax.clear()

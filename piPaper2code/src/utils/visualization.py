"""
Visualization utilities for plotting training results and analysis.

Provides matplotlib-based plotting functions.
"""

from __future__ import annotations
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional, Tuple


class PlottingUtilities:
    """Collection of plotting utilities."""
    
    def __init__(self, figsize: Tuple[int, int] = (10, 6)):
        self.figsize = figsize
        plt.style.use('seaborn-v0_8-whitegrid')
    
    def plot_learning_curve(self, history, block_size=60, title=None, save_path=None):
        """Plot learning curve."""
        fig, ax = plt.subplots(figsize=self.figsize)
        rewards = history.get_rewards()
        ax.plot(range(len(rewards)), rewards, 'k.', alpha=0.3, label='Trials')
        ax.set_xlabel('Trial')
        ax.set_ylabel('Reward')
        ax.set_title(title or 'Learning Curves')
        ax.legend()
        ax.grid(True, alpha=0.3)
        if save_path:
            fig.savefig(save_path, dpi=150)
        return fig
    
    def plot_policy_parameters(self, history, title=None, save_path=None):
        """Plot policy parameters."""
        fig, axes = plt.subplots(2, 1, figsize=self.figsize)
        means = history.get_means()
        log_vars = history.get_log_variances()
        
        for i in range(means.shape[1]):
            axes[0].plot(means[:, i], label=f'Mean {i}')
        axes[0].set_xlabel('Trial')
        axes[0].set_ylabel('Mean')
        axes[0].set_title('Policy Mean')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        for i in range(log_vars.shape[1]):
            axes[1].plot(log_vars[:, i], label=f'Log-var {i}')
        axes[1].set_xlabel('Trial')
        axes[1].set_ylabel('Log Variance')
        axes[1].set_title('Policy Variance')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.suptitle(title or 'Policy Parameters')
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        return fig


class FigureManager:
    """Manage figure instances."""
    _figures = {}
    
    @classmethod
    def save(cls, name, fig):
        cls._figures[name] = fig
    
    @classmethod
    def close(cls, name):
        plt.close(cls._figures.get(name, None))
        if name in cls._figures:
            del cls._figures[name]
    
    @classmethod
    def close_all(cls):
        for fig in cls._figures.values():
            plt.close(fig)
        cls._figures.clear()
    
    @classmethod
    def get(cls, name):
        return cls._figures.get(name)


__all__ = ['PlottingUtilities', 'FigureManager']

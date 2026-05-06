"""Pytest configuration for pi-paper2code."""

import numpy as np
import pytest
from pathlib import Path

# Add src to path
pytest_plugins = []

@pytest.fixture
def sample_action():
    """Sample action for testing."""
    return type('Action', (), {'values': np.array([0.5, 0.3])})()

@pytest.fixture
def sample_policy():
    """Sample GaussianPolicy for testing."""
    return type('Policy', (), {
        'action_dim': 2,
        'mean': np.array([0.1, 0.2]),
        'log_var': np.array([-0.5, -0.5])
    })()

@pytest.fixture
def training_log():
    """Sample training log entries."""
    return [
        {'trial': 1, 'reward': -1.0, 'rpe': -0.5},
        {'trial': 100, 'reward': 0.5, 'rpe': 0.1},
        {'trial': 1000, 'reward': 2.0, 'rpe': 1.0}
    ]

@pytest.fixture(scope='session')
def project_root():
    """Project root directory."""
    return Path(__file__).parent.parent

"""
Logging utilities for the Policy-Gradient Motor Learning project.

Provides configurable logging setup with support for console and file handlers.
"""

import logging
import sys
from typing import List, Optional


def setup_logger(
    name: str,
    level: str = "INFO",
    format_string: Optional[str] = None,
    handlers: Optional[List[str]] = None
) -> logging.Logger:
    """
    Set up and return a logger with the specified configuration.
    
    Args:
        name: Logger name (often the module __name__).
        level: Logging level as string ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL").
        format_string: Custom format string. If None, uses default format.
        handlers: List of handlers ("console", "file", "both"). Default: ["console"].
        
    Returns:
        Configured logger instance.
        
    Example:
        >>> logger = setup_logger(__name__, level="DEBUG", handlers=["console", "file"])
        >>> logger.info("Training started")
    """
    # Map string levels to logging constants
    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
    log_level = level_map.get(level.upper(), logging.INFO)
    
    # Default format
    fmt = (format_string or 
           "%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    formatter = logging.Formatter(fmt)
    
    # Initialize logger
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    
    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger
    
    # Add handlers based on configuration
    handlers = handlers or ["console"]
    
    if "console" in handlers or "both" in handlers:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    if "file" in handlers or "both" in handlers:
        file_handler = logging.FileHandler("training.log")
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def log_policy_state(logger: logging.Logger, 
                     prefix: str,
                     mean: np.ndarray,
                     log_var: np.ndarray,
                     rotation: Optional[float] = None) -> None:
    """
    Log policy state in a structured format.
    
    Args:
        logger: Logger instance to use.
        prefix: Prefix string for this log entry.
        mean: Policy mean values.
        log_var: Log-variance values.
        rotation: Optional rotation angle.
    """
    std = np.exp(log_var / 2.0)
    info_str = (f"{prefix}: mean={mean}, "
                f"log_var={log_var}, std={std}, "
                f"n_params={len(mean) * 2 + (1 if rotation is not None else 0)}")
    if rotation is not None:
        info_str += f", rotation={rotation}"
    logger.info(info_str)


__all__ = ['setup_logger', 'log_policy_state']

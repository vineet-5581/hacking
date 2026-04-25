"""
Logger Utility
"""

import logging
import sys
from pathlib import Path

# Create logs directory
Path("logs").mkdir(exist_ok=True)


def get_logger(name: str, level: str = "INFO"):
    """
    Get configured logger
    
    Args:
        name: Logger name
        level: Logging level
        
    Returns:
        Configured logger
    """
    
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        
        # File handler
        file_handler = logging.FileHandler("logs/doc_ai.log")
        file_handler.setLevel(level)
        
        # Formatter
        formatter = logging.Formatter(
            '[%(asctime)s] %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        console_handler.setFormatter(formatter)
        file_handler.setFormatter(formatter)
        
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)
        logger.setLevel(level)
    
    return logger


def setup_logging(level: str = "INFO"):
    """Setup logging for all modules"""
    
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Add new handlers
    console_handler = logging.StreamHandler(sys.stdout)
    file_handler = logging.FileHandler("logs/doc_ai.log")
    
    formatter = logging.Formatter(
        '[%(asctime)s] %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)
    
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

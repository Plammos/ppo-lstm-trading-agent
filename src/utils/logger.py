"""
Structured Logging System for the RL Trading Bot

Usage:
    from src.utils.logger import get_logger

    logger = get_logger(__name__)
    logger.info("Training started")
    logger.warning("Low memory")
    logger.error("Connection failure")
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

# Logs directory
LOG_DIR = Path(__file__).parent.parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)


class ColoredFormatter(logging.Formatter):
    """Formatter with colors for the terminal"""

    COLORS = {
        "DEBUG": "\033[36m",  # Cyan
        "INFO": "\033[32m",  # Green
        "WARNING": "\033[33m",  # Yellow
        "ERROR": "\033[31m",  # Red
        "CRITICAL": "\033[35m",  # Magenta
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, self.RESET)
        record.levelname = f"{color}{record.levelname}{self.RESET}"
        return super().format(record)


def get_logger(
    name: str,
    level: int = logging.INFO,
    log_to_file: bool = True,
    log_filename: Optional[str] = None,
) -> logging.Logger:
    """
    Creates a configured logger.

    Args:
        name: Logger name (usually __name__)
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_to_file: If True, also saves to a file
        log_filename: Log file name (default: training_YYYYMMDD.log)

    Returns:
        Configured logger

    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Training started")
        2024-12-16 14:30:00 - src.training.train - INFO - Training started
    """
    logger = logging.getLogger(name)

    # Avoid duplicating handlers
    if logger.handlers:
        return logger

    logger.setLevel(level)

    # Default format
    fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"

    # Console handler (with colors)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(ColoredFormatter(fmt, date_fmt))
    logger.addHandler(console_handler)

    # File handler (without colors)
    if log_to_file:
        if log_filename is None:
            log_filename = f"training_{datetime.now().strftime('%Y%m%d')}.log"

        file_path = LOG_DIR / "training" / log_filename
        file_path.parent.mkdir(exist_ok=True)

        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(logging.Formatter(fmt, date_fmt))
        logger.addHandler(file_handler)

    return logger


def get_live_logger(name: str = "live_trading") -> logging.Logger:
    """
    Logger specific to live trading.
    Always saves to a separate file with a precise timestamp.
    """
    logger = logging.getLogger(f"live.{name}")

    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # Format with milliseconds for trading
    fmt = "%(asctime)s.%(msecs)03d - %(levelname)s - %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"

    # Console
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(ColoredFormatter(fmt, date_fmt))
    logger.addHandler(console_handler)

    # Dated file
    log_filename = f"live_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    file_path = LOG_DIR / "live" / log_filename
    file_path.parent.mkdir(exist_ok=True)

    file_handler = logging.FileHandler(file_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(fmt, date_fmt))
    logger.addHandler(file_handler)

    return logger


# Global logger for the project
project_logger = get_logger("rl_trading_bot", log_to_file=False)

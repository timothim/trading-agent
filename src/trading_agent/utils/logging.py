"""
Logging utilities for the trading agent.

Provides structured logging with console and file output support.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Console
from rich.logging import RichHandler

if TYPE_CHECKING:
    from trading_agent.utils.config import LoggingConfig


# Global console instance for rich output
console = Console()

# Registry of configured loggers
_configured_loggers: set[str] = set()


def setup_logging(
    config: LoggingConfig | None = None,
    level: str = "INFO",
    log_file: str | Path | None = None,
    use_rich: bool = True,
) -> logging.Logger:
    """
    Set up logging configuration.

    Args:
        config: Optional LoggingConfig instance.
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_file: Optional path to log file.
        use_rich: Whether to use rich formatting for console output.

    Returns:
        Configured root logger.
    """
    if config is not None:
        level = config.level
        log_file = config.file
        use_console = config.console
        log_format = config.format
    else:
        use_console = True
        log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))

    # Remove existing handlers
    root_logger.handlers.clear()

    # Console handler
    if use_console:
        if use_rich:
            console_handler = RichHandler(
                console=console,
                show_time=True,
                show_path=False,
                rich_tracebacks=True,
                tracebacks_show_locals=True,
            )
            console_handler.setFormatter(logging.Formatter("%(message)s"))
        else:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(logging.Formatter(log_format))

        console_handler.setLevel(getattr(logging, level.upper()))
        root_logger.addHandler(console_handler)

    # File handler
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(logging.Formatter(log_format))
        file_handler.setLevel(getattr(logging, level.upper()))
        root_logger.addHandler(file_handler)

    return root_logger


def get_logger(name: str, level: str | None = None) -> logging.Logger:
    """
    Get a named logger.

    Args:
        name: Logger name (typically __name__).
        level: Optional log level override.

    Returns:
        Named logger instance.
    """
    logger = logging.getLogger(name)

    if level is not None:
        logger.setLevel(getattr(logging, level.upper()))

    return logger


class LoggerMixin:
    """Mixin class to add logging capability to any class."""

    @property
    def logger(self) -> logging.Logger:
        """Get logger for this class."""
        if not hasattr(self, "_logger"):
            self._logger = get_logger(self.__class__.__name__)
        return self._logger


def log_config(config: dict, logger: logging.Logger | None = None) -> None:
    """
    Log configuration dictionary in a readable format.

    Args:
        config: Configuration dictionary to log.
        logger: Optional logger instance.
    """
    if logger is None:
        logger = get_logger(__name__)

    logger.info("Configuration:")
    _log_dict(config, logger, indent=2)


def _log_dict(d: dict, logger: logging.Logger, indent: int = 0) -> None:
    """Recursively log dictionary contents."""
    prefix = " " * indent
    for key, value in d.items():
        if isinstance(value, dict):
            logger.info(f"{prefix}{key}:")
            _log_dict(value, logger, indent + 2)
        else:
            logger.info(f"{prefix}{key}: {value}")

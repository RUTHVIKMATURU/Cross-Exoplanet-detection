"""Structured logging setup for console and rotating file logs."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from exoplanet_pipeline.config import LoggingConfig

PACKAGE_LOGGER_NAME = "exoplanet_pipeline"


def setup_logging(
    config: LoggingConfig | None = None,
    log_dir: str | Path | None = None,
    log_file_name: str | None = None,
    run_id: str | None = None,
) -> logging.Logger:
    """Configure console + rotating file logging under the package root logger."""
    cfg = config or LoggingConfig()
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    logger.setLevel(getattr(logging, cfg.level.upper(), logging.INFO))
    logger.propagate = False

    # Clear existing handlers cleanly so repeated calls in tests/CLI never duplicate lines.
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    prefix = f"[{run_id}] " if run_id else ""
    formatter = logging.Formatter(
        fmt=f"%(asctime)s | %(levelname)-8s | %(name)s | {prefix}%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, cfg.console_level.upper(), logging.INFO))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_dir is not None:
        resolved_dir = Path(log_dir)
        resolved_dir.mkdir(parents=True, exist_ok=True)
        file_name = log_file_name or cfg.log_file
        file_handler = RotatingFileHandler(
            resolved_dir / file_name,
            maxBytes=cfg.max_bytes,
            backupCount=cfg.backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(getattr(logging, cfg.file_level.upper(), logging.DEBUG))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger under the exoplanet_pipeline namespace."""
    if not name:
        return logging.getLogger(PACKAGE_LOGGER_NAME)
    if name.startswith(PACKAGE_LOGGER_NAME):
        return logging.getLogger(name)
    return logging.getLogger(f"{PACKAGE_LOGGER_NAME}.{name}")

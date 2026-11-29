"""Cross-Mission Exoplanet Detection Data Acquisition & Preprocessing Framework."""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ConfigValidationError",
    "PipelineConfig",
    "load_config",
    "setup_logging",
    "get_logger",
]


def __getattr__(name: str) -> Any:
    if name in {"ConfigValidationError", "PipelineConfig", "load_config"}:
        from exoplanet_pipeline import config

        return getattr(config, name)
    if name in {"setup_logging", "get_logger"}:
        from exoplanet_pipeline import logging_config

        return getattr(logging_config, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

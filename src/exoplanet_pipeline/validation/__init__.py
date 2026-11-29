"""Data quality validation and reporting modules."""

from __future__ import annotations

from typing import Any

__all__ = [
    "DataValidator",
    "QualityReportResult",
    "ValidationIssue",
    "ValidationResult",
    "generate_quality_report",
]

_MODULE_MAP = {
    "DataValidator": "data_validator",
    "ValidationIssue": "data_validator",
    "ValidationResult": "data_validator",
    "QualityReportResult": "quality_report",
    "generate_quality_report": "quality_report",
}


def __getattr__(name: str) -> Any:
    mod_name = _MODULE_MAP.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(f"exoplanet_pipeline.validation.{mod_name}")
    return getattr(module, name)

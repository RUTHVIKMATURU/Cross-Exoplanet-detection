"""Numerical feature extraction for tabular models such as XGBoost."""

from __future__ import annotations

from typing import Any

__all__ = [
    "FEATURE_COLUMNS",
    "extract_features_from_processing_run",
    "extract_lightcurve_features",
    "save_feature_table",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from exoplanet_pipeline.features import feature_extractor

        return getattr(feature_extractor, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

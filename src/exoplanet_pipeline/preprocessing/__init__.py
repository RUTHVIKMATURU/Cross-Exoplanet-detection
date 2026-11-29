"""Independent, configurable light-curve preprocessing modules."""

from __future__ import annotations

from typing import Any

__all__ = [
    "Ephemeris",
    "LightCurveData",
    "PreprocessingPipeline",
    "PreprocessingSummary",
    "compute_transit_mask",
    "detrend_lightcurve",
    "filter_quality",
    "fold_lightcurve",
    "handle_missing_values",
    "load_lightcurve_from_fits",
    "normalize_flux",
    "remove_outliers",
    "resample_lightcurve",
    "resample_series",
    "resolve_quality_bitmask",
    "run_preprocessing_batch",
]

_MODULE_MAP = {
    "Ephemeris": "lightcurve_data",
    "LightCurveData": "lightcurve_data",
    "load_lightcurve_from_fits": "lightcurve_data",
    "filter_quality": "quality_filter",
    "resolve_quality_bitmask": "quality_filter",
    "handle_missing_values": "missing_values",
    "compute_transit_mask": "outlier_removal",
    "remove_outliers": "outlier_removal",
    "detrend_lightcurve": "detrending",
    "normalize_flux": "normalization",
    "fold_lightcurve": "phase_folding",
    "resample_lightcurve": "resampling",
    "resample_series": "resampling",
    "PreprocessingPipeline": "pipeline",
    "PreprocessingSummary": "pipeline",
    "run_preprocessing_batch": "pipeline",
}


def __getattr__(name: str) -> Any:
    mod_name = _MODULE_MAP.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(f"exoplanet_pipeline.preprocessing.{mod_name}")
    return getattr(module, name)

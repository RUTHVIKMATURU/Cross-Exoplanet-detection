"""Model-specific sequence, feature, and metadata exporters."""

from __future__ import annotations

from typing import Any

__all__ = [
    "FeatureExportResult",
    "SequenceExportResult",
    "assign_target_splits",
    "export_sequence_dataset",
    "export_xgboost_features",
    "save_split_metadata",
    "verify_no_target_leakage",
]

_MODULE_MAP = {
    "FeatureExportResult": "feature_exporter",
    "export_xgboost_features": "feature_exporter",
    "SequenceExportResult": "sequence_exporter",
    "export_sequence_dataset": "sequence_exporter",
    "assign_target_splits": "metadata_exporter",
    "save_split_metadata": "metadata_exporter",
    "verify_no_target_leakage": "metadata_exporter",
}


def __getattr__(name: str) -> Any:
    mod_name = _MODULE_MAP.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(f"exoplanet_pipeline.export.{mod_name}")
    return getattr(module, name)

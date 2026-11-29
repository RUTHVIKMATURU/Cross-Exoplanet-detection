"""Light-curve acquisition, MAST client, dataset ingestion, and target mapping modules."""

from __future__ import annotations

from typing import Any

__all__ = [
    "DownloadManager",
    "DownloadOutcome",
    "DownloadSummary",
    "IngestionResult",
    "LightcurveDownloader",
    "LocalCatalogResolver",
    "MastClient",
    "NasaExoplanetArchiveResolver",
    "SearchResultItem",
    "TargetResolution",
    "TargetResolver",
    "create_balanced_sample",
    "ingest_dataset",
    "ingest_from_settings",
    "load_raw_catalog",
    "map_columns",
    "normalize_labels",
    "parse_star_id",
    "resolve_targets",
    "retry_with_backoff",
    "save_ingestion_reports",
]

_MODULE_MAP = {
    "IngestionResult": "dataset_ingestor",
    "create_balanced_sample": "dataset_ingestor",
    "ingest_dataset": "dataset_ingestor",
    "ingest_from_settings": "dataset_ingestor",
    "load_raw_catalog": "dataset_ingestor",
    "map_columns": "dataset_ingestor",
    "normalize_labels": "dataset_ingestor",
    "save_ingestion_reports": "dataset_ingestor",
    "LocalCatalogResolver": "target_mapper",
    "NasaExoplanetArchiveResolver": "target_mapper",
    "TargetResolution": "target_mapper",
    "TargetResolver": "target_mapper",
    "parse_star_id": "target_mapper",
    "resolve_targets": "target_mapper",
    "MastClient": "mast_client",
    "SearchResultItem": "mast_client",
    "retry_with_backoff": "mast_client",
    "DownloadOutcome": "lightcurve_downloader",
    "LightcurveDownloader": "lightcurve_downloader",
    "DownloadManager": "download_manager",
    "DownloadSummary": "download_manager",
}


def __getattr__(name: str) -> Any:
    mod_name = _MODULE_MAP.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(f"exoplanet_pipeline.acquisition.{mod_name}")
    return getattr(module, name)

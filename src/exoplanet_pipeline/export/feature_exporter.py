"""XGBoost tabular feature matrix exporter (CSV & Parquet) with strict leakage checks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from exoplanet_pipeline.config import PipelineConfig
from exoplanet_pipeline.export.metadata_exporter import assign_target_splits, save_split_metadata
from exoplanet_pipeline.features.feature_extractor import (
    FEATURE_COLUMNS,
    extract_features_directly_from_manifest,
    extract_features_from_processing_run,
)
from exoplanet_pipeline.logging_config import get_logger
from exoplanet_pipeline.storage.manifest import atomic_write_csv

logger = get_logger(__name__)

_FORBIDDEN_LEAKAGE_COLUMNS = frozenset(
    {
        "binary_label",
        "label",
        "raw_label",
        "disposition",
        "koi_disposition",
        "koi_pdisposition",
        "koi_score",
        "koi_fpflag_nt",
        "koi_fpflag_ss",
        "koi_fpflag_co",
        "koi_fpflag_ec",
        "split",
    }
)


@dataclass
class FeatureExportResult:
    """Summary and file paths produced by exporting an XGBoost feature dataset."""

    run_id: str
    mission: str
    total_samples: int
    feature_columns: tuple[str, ...]
    output_dir: Path
    files: dict[str, Path]


def _write_table_formats(df: pd.DataFrame, out_dir: Path, stem: str, formats: tuple[str, ...]) -> dict[str, Path]:
    written: dict[str, Path] = {}
    if "csv" in formats:
        p_csv = out_dir / f"{stem}.csv"
        atomic_write_csv(df, p_csv)
        written[f"{stem}_csv"] = p_csv
    if "parquet" in formats:
        p_pq = out_dir / f"{stem}.parquet"
        df.to_parquet(p_pq, index=False)
        written[f"{stem}_parquet"] = p_pq
    return written


def export_xgboost_features(
    config: PipelineConfig,
    processing_run_dir: str | Path | None = None,
    feature_df: pd.DataFrame | None = None,
    input_catalog_path: str | Path | None = None,
    mission: str = "Kepler",
    output_dir: str | Path | None = None,
    require_binary_labels: bool = True,
    show_progress: bool = True,
    workers: int = 1,
) -> FeatureExportResult:
    """Export target-split XGBoost feature matrices (X) and labels (y) in CSV and Parquet.

    Strictly guarantees that planet labels and catalog-only leakage fields never appear in X.
    """
    if feature_df is not None:
        df = feature_df.copy()
    elif input_catalog_path is not None and processing_run_dir is None:
        df = extract_features_directly_from_manifest(
            config=config,
            input_catalog_path=input_catalog_path,
            mission=mission,
            show_progress=show_progress,
            workers=workers,
        )
    elif processing_run_dir is not None:
        df = extract_features_from_processing_run(
            config=config,
            processing_run_dir=processing_run_dir,
            show_progress=show_progress,
            workers=workers,
        )
    else:
        raise ValueError("Either processing_run_dir, input_catalog_path, or feature_df must be provided")

    if require_binary_labels:
        df["binary_label"] = pd.to_numeric(df["binary_label"], errors="coerce")
        df = df[df["binary_label"].isin([0, 1])].copy()
        df["binary_label"] = df["binary_label"].astype(np.int64)

    if df.empty:
        raise ValueError("No eligible labeled feature rows found for XGBoost export")

    feature_cols = tuple(c for c in FEATURE_COLUMNS if c in df.columns)
    leak_overlap = set(feature_cols) & _FORBIDDEN_LEAKAGE_COLUMNS
    if leak_overlap:
        raise AssertionError(f"Forbidden label/leakage columns detected in features: {leak_overlap}")

    split_df = assign_target_splits(df, config.settings.splitting, mission=mission)

    run_id = config.generate_run_id(prefix=f"export_xgb_{mission.lower()}")
    out_dir = Path(output_dir) if output_dir else (config.paths["features_dir"] / f"{mission.lower()}_{run_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    formats = config.preprocessing.export.xgboost_formats
    files: dict[str, Path] = {}

    # Export full combined metadata+features table AND strictly separated X / y per split
    files.update(_write_table_formats(split_df, out_dir, "features_with_metadata_all", formats))
    files.update(_write_table_formats(split_df[list(feature_cols)], out_dir, "X_all", formats))
    y_all_df = split_df[["target_id", "planet_id", "binary_label", "split"]].copy()
    files.update(_write_table_formats(y_all_df, out_dir, "y_all", formats))

    for split_name in sorted(split_df["split"].unique().tolist()):
        part = split_df[split_df["split"] == split_name]
        X_part = part[list(feature_cols)].copy()
        y_part = part[["binary_label"]].copy()

        files.update(_write_table_formats(X_part, out_dir, f"X_{split_name}", formats))
        files.update(_write_table_formats(y_part, out_dir, f"y_{split_name}", formats))
        np.save(out_dir / f"y_{split_name}.npy", part["binary_label"].to_numpy(dtype=np.int64))

    meta_files = save_split_metadata(split_df, out_dir, mission=mission, run_id=run_id)
    files.update(meta_files)

    schema = {
        "run_id": run_id,
        "mission": mission,
        "total_samples": int(len(split_df)),
        "num_features": len(feature_cols),
        "feature_columns": list(feature_cols),
        "label_column": "binary_label",
        "formats": list(formats),
    }
    schema_path = out_dir / "feature_schema.json"
    with schema_path.open("w", encoding="utf-8") as handle:
        json.dump(schema, handle, indent=2)
    files["feature_schema"] = schema_path

    logger.info(
        "Exported XGBoost features (%s): %d samples x %d features -> %s",
        mission,
        len(split_df),
        len(feature_cols),
        out_dir,
    )
    return FeatureExportResult(
        run_id=run_id,
        mission=mission,
        total_samples=int(len(split_df)),
        feature_columns=feature_cols,
        output_dir=out_dir,
        files=files,
    )

"""Model-specific sequence dataset exporter for 1D-CNN and LSTM architectures."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from exoplanet_pipeline.config import PipelineConfig
from exoplanet_pipeline.export.metadata_exporter import assign_target_splits, save_split_metadata
from exoplanet_pipeline.logging_config import get_logger
from exoplanet_pipeline.preprocessing.resampling import resample_series
from exoplanet_pipeline.storage.manifest import atomic_write_csv

logger = get_logger(__name__)


@dataclass
class SequenceExportResult:
    """Summary and file paths produced by exporting a 1D-CNN or LSTM sequence dataset."""

    run_id: str
    mission: str
    model_type: str
    sequence_length: int
    total_samples: int
    shapes: dict[str, tuple[int, ...]]
    output_dir: Path
    files: dict[str, Path]


def _extract_fixed_sequence(
    npz_path: Path,
    sequence_length: int,
    resampling_method: str,
    guard_full_quarter: bool,
) -> np.ndarray:
    """Load or safely resample a light curve to exact shape (sequence_length,)."""
    with np.load(npz_path) as arrs:
        if "resampled_flux" in arrs and len(arrs["resampled_flux"]) == sequence_length:
            seq = np.asarray(arrs["resampled_flux"], dtype=np.float32)
        elif "folded_phase" in arrs and "folded_flux" in arrs and len(arrs["folded_phase"]) >= 2:
            _, seq_f64, _ = resample_series(
                coord=arrs["folded_phase"],
                flux=arrs["folded_flux"],
                flux_err=arrs["folded_flux_err"] if "folded_flux_err" in arrs else None,
                sequence_length=sequence_length,
                method=resampling_method,
            )
            seq = np.asarray(seq_f64, dtype=np.float32)
        else:
            time_arr = np.asarray(arrs["time"], dtype=float)
            flux_arr = np.asarray(arrs["flux"], dtype=float)
            span = float(np.max(time_arr) - np.min(time_arr)) if len(time_arr) >= 2 else 0.0
            if guard_full_quarter and span > 10.0:
                raise ValueError(
                    f"Cannot export un-folded {span:.1f}-day curve {npz_path.name} as a "
                    f"{sequence_length}-step sequence while guard_full_quarter_downsample=True. "
                    "Re-run preprocessing with phase_folding enabled."
                )
            _, seq_f64, _ = resample_series(
                coord=time_arr,
                flux=flux_arr,
                flux_err=None,
                sequence_length=sequence_length,
                method=resampling_method,
            )
            seq = np.asarray(seq_f64, dtype=np.float32)

    if len(seq) != sequence_length or not np.all(np.isfinite(seq)):
        raise ValueError(f"Exported sequence from {npz_path.name} is invalid or non-finite")
    return seq


def export_sequence_dataset(
    config: PipelineConfig,
    processing_run_dir: str | Path,
    mission: str = "Kepler",
    model_type: str = "cnn",
    sequence_length: int | None = None,
    output_dir: str | Path | None = None,
    require_binary_labels: bool = True,
) -> SequenceExportResult:
    """Export target-grouped (N, sequence_length, 1) X and (N,) y arrays for 1D-CNN or LSTM."""
    model_norm = model_type.strip().lower()
    if model_norm not in {"cnn", "lstm"}:
        raise ValueError(f"model_type must be 'cnn' or 'lstm', got '{model_type}'")

    seq_len = sequence_length or (
        config.preprocessing.export.cnn_sequence_length
        if model_norm == "cnn"
        else config.preprocessing.export.lstm_sequence_length
    )

    run_dir = Path(processing_run_dir)
    index_path = run_dir / "processing_index.csv"
    if not index_path.exists():
        raise FileNotFoundError(f"processing_index.csv not found in {run_dir}")

    index_df = pd.read_csv(index_path)
    df = index_df[index_df["status"] == "success"].copy()
    if require_binary_labels:
        df["binary_label"] = pd.to_numeric(df["binary_label"], errors="coerce")
        df = df[df["binary_label"].isin([0, 1])].copy()
        df["binary_label"] = df["binary_label"].astype(np.int64)

    if df.empty:
        raise ValueError("No eligible labeled processed records found for sequence export")

    split_df = assign_target_splits(df, config.settings.splitting, mission=mission)

    run_id = config.generate_run_id(prefix=f"export_{model_norm}_{mission.lower()}")
    out_dir = (
        Path(output_dir)
        if output_dir
        else (config.get_mission_processed_dir(mission) / "exports" / f"{model_norm}_{run_id}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    sequences: list[np.ndarray] = []
    valid_indices: list[int] = []
    for idx, row in split_df.iterrows():
        npz_path = Path(str(row["processed_npz_path"]))
        if not npz_path.is_absolute():
            npz_path = config.project_root / npz_path
        seq = _extract_fixed_sequence(
            npz_path=npz_path,
            sequence_length=seq_len,
            resampling_method=config.preprocessing.resampling.method,
            guard_full_quarter=config.preprocessing.resampling.guard_full_quarter_downsample,
        )
        sequences.append(seq)
        valid_indices.append(idx)

    split_df = split_df.loc[valid_indices].reset_index(drop=True)
    X_all = np.stack(sequences, axis=0).astype(np.float32)[..., np.newaxis]  # (N, sequence_length, 1)
    y_all = split_df["binary_label"].to_numpy(dtype=np.int64)

    if X_all.ndim != 3 or X_all.shape[1:] != (seq_len, 1):
        raise AssertionError(f"Unexpected sequence export shape {X_all.shape}")

    files: dict[str, Path] = {}
    shapes: dict[str, tuple[int, ...]] = {
        "X_all": tuple(X_all.shape),
        "y_all": tuple(y_all.shape),
    }

    all_npz = out_dir / f"{model_norm}_dataset_all.npz"
    np.savez_compressed(all_npz, X=X_all, y=y_all)
    files["dataset_all_npz"] = all_npz

    for split_name in sorted(split_df["split"].unique().tolist()):
        mask = (split_df["split"] == split_name).to_numpy()
        X_split = X_all[mask]
        y_split = y_all[mask]

        x_path = out_dir / f"X_{split_name}.npy"
        y_path = out_dir / f"y_{split_name}.npy"
        np.save(x_path, X_split)
        np.save(y_path, y_split)
        files[f"X_{split_name}"] = x_path
        files[f"y_{split_name}"] = y_path
        shapes[f"X_{split_name}"] = tuple(X_split.shape)
        shapes[f"y_{split_name}"] = tuple(y_split.shape)

    meta_files = save_split_metadata(split_df, out_dir, mission=mission, run_id=run_id)
    files.update(meta_files)

    index_out = out_dir / "sample_index.csv"
    atomic_write_csv(split_df, index_out)
    files["sample_index"] = index_out

    manifest_info = {
        "run_id": run_id,
        "mission": mission,
        "model_type": model_norm,
        "sequence_length": seq_len,
        "total_samples": int(len(split_df)),
        "shapes": {k: list(v) for k, v in shapes.items()},
        "source_processing_run": str(run_dir),
    }
    manifest_json = out_dir / "export_manifest.json"
    with manifest_json.open("w", encoding="utf-8") as handle:
        json.dump(manifest_info, handle, indent=2)
    files["export_manifest"] = manifest_json

    logger.info(
        "Exported %s dataset (%s): X_all=%s, y_all=%s -> %s",
        model_norm.upper(),
        mission,
        X_all.shape,
        y_all.shape,
        out_dir,
    )
    return SequenceExportResult(
        run_id=run_id,
        mission=mission,
        model_type=model_norm,
        sequence_length=seq_len,
        total_samples=int(len(split_df)),
        shapes=shapes,
        output_dir=out_dir,
        files=files,
    )

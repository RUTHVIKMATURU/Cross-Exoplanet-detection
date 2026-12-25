"""Configurable end-to-end preprocessing pipeline with provenance tracking."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from exoplanet_pipeline.acquisition.dataset_ingestor import ingest_from_settings
from exoplanet_pipeline.config import PipelineConfig, PreprocessingConfig
from exoplanet_pipeline.logging_config import get_logger
from exoplanet_pipeline.preprocessing.detrending import detrend_lightcurve
from exoplanet_pipeline.preprocessing.lightcurve_data import (
    Ephemeris,
    LightCurveData,
    load_lightcurve_from_fits,
)
from exoplanet_pipeline.preprocessing.missing_values import handle_missing_values
from exoplanet_pipeline.preprocessing.normalization import normalize_flux
from exoplanet_pipeline.preprocessing.outlier_removal import remove_outliers
from exoplanet_pipeline.preprocessing.phase_folding import fold_lightcurve
from exoplanet_pipeline.preprocessing.quality_filter import filter_quality
from exoplanet_pipeline.preprocessing.resampling import resample_lightcurve
from exoplanet_pipeline.storage.manifest import DownloadManifest, atomic_write_csv

logger = get_logger(__name__)


@dataclass
class PreprocessingSummary:
    """Summary metrics produced by a batch preprocessing run."""

    run_id: str
    mission: str
    preprocessing_version: str
    total_products_attempted: int
    products_succeeded: int
    products_failed: int
    output_dir: str
    index_path: str
    config_snapshot_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PreprocessingPipeline:
    """Executes independent YAML-configured light-curve preprocessing steps."""

    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config

    def process_lightcurve(self, lc: LightCurveData) -> LightCurveData:
        """Apply all enabled preprocessing steps sequentially to a LightCurveData instance."""
        filter_quality(lc, self.config.quality_filter)
        handle_missing_values(lc, self.config.missing_values)
        remove_outliers(lc, self.config.outlier_removal)
        detrend_lightcurve(lc, self.config.detrending)
        normalize_flux(lc, self.config.normalization)
        fold_lightcurve(lc, self.config.phase_folding)
        resample_lightcurve(lc, self.config.resampling)

        lc.stats["final_time_cadences"] = int(len(lc.time))
        lc.stats["final_folded_cadences"] = int(len(lc.folded_phase)) if lc.folded_phase is not None else 0
        lc.stats["final_resampled_length"] = int(len(lc.resampled_flux)) if lc.resampled_flux is not None else 0
        return lc

    def process_fits_file(
        self,
        fits_path: str | Path,
        mission: str,
        target_id: str,
        flux_column: str = "pdcsap_flux",
        ephemeris: Ephemeris | None = None,
    ) -> LightCurveData:
        """Load a raw FITS file without modifying it and run the configured preprocessing."""
        lc = load_lightcurve_from_fits(
            fits_path=fits_path,
            mission=mission,
            target_id=target_id,
            flux_column=flux_column,
            ephemeris=ephemeris,
        )
        return self.process_lightcurve(lc)

    def save_processed_product(
        self,
        lc: LightCurveData,
        output_dir: Path,
        run_id: str,
        product_stem: str,
    ) -> tuple[Path, Path]:
        """Save processed arrays (.npz) with raw arrays preserved + JSON provenance sidecar."""
        output_dir.mkdir(parents=True, exist_ok=True)
        npz_path = output_dir / f"{product_stem}.npz"
        meta_path = output_dir / f"{product_stem}_provenance.json"

        arrays: dict[str, np.ndarray] = {
            "time": lc.time,
            "flux": lc.flux,
        }
        if self.config.preserve_raw_arrays:
            arrays["raw_time"] = lc.raw_time
            arrays["raw_flux"] = lc.raw_flux
            if lc.raw_flux_err is not None:
                arrays["raw_flux_err"] = lc.raw_flux_err
            if lc.raw_quality is not None:
                arrays["raw_quality"] = lc.raw_quality
            if lc.raw_cadenceno is not None:
                arrays["raw_cadenceno"] = lc.raw_cadenceno

        if lc.flux_err is not None:
            arrays["flux_err"] = lc.flux_err
        if lc.quality is not None:
            arrays["quality"] = lc.quality
        if lc.cadenceno is not None:
            arrays["cadenceno"] = lc.cadenceno
        if lc.folded_phase is not None and lc.folded_flux is not None:
            arrays["folded_phase"] = lc.folded_phase
            arrays["folded_flux"] = lc.folded_flux
            if lc.folded_flux_err is not None:
                arrays["folded_flux_err"] = lc.folded_flux_err
        if lc.resampled_coord is not None and lc.resampled_flux is not None:
            arrays["resampled_coord"] = lc.resampled_coord
            arrays["resampled_flux"] = lc.resampled_flux
            if lc.resampled_flux_err is not None:
                arrays["resampled_flux_err"] = lc.resampled_flux_err

        np.savez_compressed(npz_path, **arrays)

        provenance = {
            "run_id": run_id,
            "processing_version": self.config.version,
            "processed_at_utc": datetime.now(timezone.utc).isoformat(),
            "mission": lc.mission,
            "target_id": lc.target_id,
            "quarter": lc.quarter,
            "sector": lc.sector,
            "campaign": lc.campaign,
            "source_fits_path": lc.source_fits_path,
            "npz_path": str(npz_path),
            "ephemeris": asdict(lc.ephemeris) if lc.ephemeris is not None else None,
            "normalization_params": lc.normalization_params,
            "stats": lc.stats,
            "applied_steps": lc.applied_steps,
            "preprocessing_config": asdict(self.config),
        }
        with meta_path.open("w", encoding="utf-8") as handle:
            json.dump(provenance, handle, indent=2)

        return npz_path, meta_path


def _preprocess_single_task(task: tuple[Any, ...]) -> dict[str, Any]:
    """Worker-safe helper to preprocess one (FITS, ephemeris) observation and return an index row."""
    (
        pre_cfg,
        project_root,
        run_id,
        mission,
        flux_column,
        obs_output_dir,
        raw_rel,
        fits_path,
        tid,
        eph,
        pid_tag,
        stem,
        fallback_quarter,
        fallback_sector,
    ) = task
    pipeline = PreprocessingPipeline(pre_cfg)
    try:
        lc = pipeline.process_fits_file(
            fits_path=fits_path,
            mission=mission,
            target_id=tid,
            flux_column=flux_column,
            ephemeris=eph,
        )
        npz_path, meta_path = pipeline.save_processed_product(
            lc=lc,
            output_dir=obs_output_dir,
            run_id=run_id,
            product_stem=stem,
        )
        return {
            "run_id": run_id,
            "mission": mission,
            "target_id": tid,
            "planet_id": pid_tag,
            "binary_label": eph.binary_label if eph is not None else "",
            "quarter": lc.quarter if lc.quarter is not None else "",
            "sector": lc.sector if lc.sector is not None else "",
            "source_fits_path": raw_rel,
            "processed_npz_path": str(npz_path.relative_to(project_root)).replace("\\", "/"),
            "provenance_json_path": str(meta_path.relative_to(project_root)).replace("\\", "/"),
            "raw_num_cadences": lc.stats.get("raw_num_cadences", 0),
            "final_time_cadences": lc.stats.get("final_time_cadences", 0),
            "removed_quality_cadences": lc.stats.get("removed_quality_cadences", 0),
            "removed_missing_cadences": lc.stats.get("removed_missing_cadences", 0),
            "removed_outlier_cadences": lc.stats.get("removed_outlier_cadences", 0),
            "phase_folded": lc.stats.get("phase_folded", False),
            "final_resampled_length": lc.stats.get("final_resampled_length", 0),
            "status": "success",
            "error_message": "",
        }
    except Exception as exc:
        logger.error("Preprocessing failed for %s (%s): %s", fits_path, pid_tag, exc)
        return {
            "run_id": run_id,
            "mission": mission,
            "target_id": tid,
            "planet_id": pid_tag,
            "binary_label": eph.binary_label if eph is not None else "",
            "quarter": fallback_quarter,
            "sector": fallback_sector,
            "source_fits_path": raw_rel,
            "processed_npz_path": "",
            "provenance_json_path": "",
            "raw_num_cadences": 0,
            "final_time_cadences": 0,
            "removed_quality_cadences": 0,
            "removed_missing_cadences": 0,
            "removed_outlier_cadences": 0,
            "phase_folded": False,
            "final_resampled_length": 0,
            "status": "failed",
            "error_message": str(exc),
        }


def run_preprocessing_batch(
    config: PipelineConfig,
    mission: str = "Kepler",
    input_catalog_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    target_ids: list[str] | None = None,
    limit: int | None = None,
    show_progress: bool = True,
    workers: int = 1,
) -> PreprocessingSummary:
    """Run YAML-configured preprocessing over downloaded raw FITS products in the manifest."""
    config.ensure_directories()
    run_id = config.generate_run_id(prefix=f"preproc_{mission.lower()}")
    snapshot_path = config.save_snapshot(run_id=run_id)

    effective_manifest_path = (
        Path(manifest_path)
        if manifest_path is not None
        else (config.paths["manifests_dir"] / f"{mission.lower()}_manifest.csv")
    )
    manifest = DownloadManifest(effective_manifest_path)
    manifest_df = manifest.to_dataframe()

    valid_rows = manifest_df[
        manifest_df["download_status"].isin(["downloaded", "skipped_existing"])
    ].copy()
    if target_ids:
        wanted = {str(t).strip() for t in target_ids}
        valid_rows = valid_rows[valid_rows["target_id"].isin(wanted)].copy()
    if limit is not None and limit > 0:
        limited_tids = list(dict.fromkeys(valid_rows["target_id"].tolist()))[:limit]
        valid_rows = valid_rows[valid_rows["target_id"].isin(limited_tids)].copy()

    # Optional ephemeris lookup per target_id (supports multi-planet targets)
    ephemeris_by_target: dict[str, list[Ephemeris]] = {}
    if input_catalog_path is not None:
        ingested = ingest_from_settings(input_catalog_path, config.settings, mission=mission)
        cat = ingested.catalog_df
        for _, row in cat[cat["target_id"].notna()].iterrows():
            tid = str(row["target_id"])
            eph = Ephemeris(
                orbital_period=float(row["orbital_period"]) if pd.notna(row["orbital_period"]) else None,
                transit_epoch=float(row["transit_epoch"]) if pd.notna(row["transit_epoch"]) else None,
                transit_duration_days=(
                    float(row["transit_duration_days"]) if pd.notna(row["transit_duration_days"]) else None
                ),
                planet_id=str(row["planet_id"]) if pd.notna(row["planet_id"]) else None,
                binary_label=int(row["binary_label"]) if pd.notna(row["binary_label"]) else None,
            )
            ephemeris_by_target.setdefault(tid, []).append(eph)
        if ephemeris_by_target:
            valid_rows = valid_rows[valid_rows["target_id"].isin(ephemeris_by_target.keys())].copy()
        else:
            valid_rows = valid_rows.iloc[0:0].copy()

    mission_cfg = config.download.get_mission(mission)
    run_output_dir = config.get_mission_processed_dir(mission) / run_id
    obs_output_dir = run_output_dir / "observations"
    obs_output_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[Any, ...]] = []
    for row in valid_rows.to_dict(orient="records"):
        tid = str(row["target_id"])
        raw_rel = str(row["file_path"])
        fits_path = Path(raw_rel)
        if not fits_path.is_absolute():
            fits_path = config.project_root / fits_path

        ephemerides = ephemeris_by_target.get(tid) or [None]
        for eph in ephemerides:
            pid_tag = eph.planet_id if (eph is not None and eph.planet_id) else "star"
            stem = f"{tid}_{Path(row['product_filename']).stem}_{pid_tag}".replace(" ", "_")
            tasks.append(
                (
                    config.preprocessing,
                    config.project_root,
                    run_id,
                    mission,
                    mission_cfg.flux_column,
                    obs_output_dir,
                    raw_rel,
                    fits_path,
                    tid,
                    eph,
                    pid_tag,
                    stem,
                    row.get("quarter", ""),
                    row.get("sector", ""),
                )
            )

    effective_workers = max(1, int(workers))
    if effective_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(effective_workers, len(tasks))) as pool:
            index_rows = list(
                tqdm(
                    pool.map(_preprocess_single_task, tasks, chunksize=16),
                    total=len(tasks),
                    desc=f"Preprocessing {mission}",
                    unit="obs",
                    disable=not show_progress,
                )
            )
    else:
        index_rows = [
            _preprocess_single_task(task)
            for task in tqdm(tasks, desc=f"Preprocessing {mission}", unit="obs", disable=not show_progress)
        ]

    succeeded = sum(1 for r in index_rows if r["status"] == "success")
    failed = len(index_rows) - succeeded

    index_path = run_output_dir / "processing_index.csv"
    atomic_write_csv(pd.DataFrame(index_rows), index_path)

    summary = PreprocessingSummary(
        run_id=run_id,
        mission=mission,
        preprocessing_version=config.preprocessing.version,
        total_products_attempted=len(index_rows),
        products_succeeded=succeeded,
        products_failed=failed,
        output_dir=str(run_output_dir),
        index_path=str(index_path),
        config_snapshot_path=str(snapshot_path),
    )
    with (run_output_dir / "processing_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary.to_dict(), handle, indent=2)

    logger.info(
        "Preprocessing run %s complete: attempted=%d, succeeded=%d, failed=%d",
        run_id,
        summary.total_products_attempted,
        succeeded,
        failed,
    )
    return summary

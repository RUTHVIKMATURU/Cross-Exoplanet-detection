"""Numerical light-curve feature extraction for tabular ML models (e.g., XGBoost).

All features are derived strictly from light-curve arrays and metadata available at
inference time; catalog labels and ground-truth dispositions are never used as features.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from tqdm import tqdm

from exoplanet_pipeline.config import PipelineConfig
from exoplanet_pipeline.logging_config import get_logger
from exoplanet_pipeline.preprocessing.lightcurve_data import Ephemeris, LightCurveData
from exoplanet_pipeline.storage.manifest import atomic_write_csv

logger = get_logger(__name__)

FEATURE_COLUMNS: tuple[str, ...] = (
    "flux_mean",
    "flux_median",
    "flux_std",
    "flux_var",
    "flux_min",
    "flux_max",
    "flux_skew",
    "flux_kurtosis",
    "flux_p01",
    "flux_p05",
    "flux_p10",
    "flux_p25",
    "flux_p50",
    "flux_p75",
    "flux_p90",
    "flux_p95",
    "flux_p99",
    "flux_mad",
    "flux_iqr",
    "flux_amplitude",
    "flux_p95_p05_range",
    "transit_depth_est",
    "transit_duration_est",
    "snr_est",
    "missing_data_fraction",
    "num_observations",
)


def _estimate_transit_metrics(lc: LightCurveData) -> tuple[float, float, float]:
    """Estimate transit depth, phase duration, and SNR directly from folded flux when available."""
    if lc.folded_phase is None or lc.folded_flux is None or len(lc.folded_phase) < 10:
        return float("nan"), float("nan"), float("nan")

    phase = np.asarray(lc.folded_phase, dtype=float)
    flux = np.asarray(lc.folded_flux, dtype=float)
    finite = np.isfinite(phase) & np.isfinite(flux)
    phase = phase[finite]
    flux = flux[finite]
    if len(phase) < 10:
        return float("nan"), float("nan"), float("nan")

    # Out-of-transit reference outside |phase| > 0.10 (fallback to outer quartiles if window narrower)
    oot_mask = np.abs(phase) > 0.10
    if np.sum(oot_mask) < 5:
        oot_mask = np.abs(phase) > 0.5 * float(np.max(np.abs(phase)))
    if np.sum(oot_mask) < 3:
        return float("nan"), float("nan"), float("nan")

    oot_flux = flux[oot_mask]
    oot_med = float(np.median(oot_flux))
    oot_mad = float(np.median(np.abs(oot_flux - oot_med)))
    oot_sigma = 1.4826 * oot_mad if oot_mad > 0 else float(np.std(oot_flux))

    in_mask = np.abs(phase) <= 0.05
    if np.sum(in_mask) < 2:
        return float("nan"), float("nan"), float("nan")

    in_flux = flux[in_mask]
    # Use 10th percentile in transit window to resist single-point downward outliers
    in_level = float(np.percentile(in_flux, 10))
    depth = max(0.0, oot_med - in_level)

    # Estimate duration in phase units as fraction of phase span below half-depth
    if depth > 0 and oot_sigma > 0:
        half_level = oot_med - 0.5 * depth
        below_half = phase[in_mask][in_flux <= half_level]
        if len(below_half) >= 2:
            duration_phase = float(np.max(below_half) - np.min(below_half))
        else:
            duration_phase = 0.0
        n_dip = max(1, int(np.sum(in_flux <= half_level)))
        snr = float(depth / (oot_sigma / np.sqrt(n_dip)))
    else:
        duration_phase = 0.0
        snr = 0.0

    return float(depth), float(duration_phase), float(snr)


def extract_lightcurve_features(
    lc: LightCurveData,
    missing_data_fraction: float | None = None,
    num_observations: int | None = None,
) -> dict[str, float]:
    """Extract non-leaking statistical and transit-morphology features from a light curve."""
    flux = np.asarray(lc.flux, dtype=float)
    finite_flux = flux[np.isfinite(flux)]

    raw_n = int(len(lc.raw_time)) if len(lc.raw_time) > 0 else int(len(flux))
    if missing_data_fraction is None:
        removed_missing = float(lc.stats.get("removed_missing_cadences", 0))
        missing_frac = float(removed_missing / raw_n) if raw_n > 0 else 0.0
    else:
        missing_frac = float(missing_data_fraction)

    n_obs = int(num_observations) if num_observations is not None else int(len(finite_flux))

    if len(finite_flux) == 0:
        out = {col: float("nan") for col in FEATURE_COLUMNS}
        out["missing_data_fraction"] = missing_frac
        out["num_observations"] = float(n_obs)
        return out

    mean_val = float(np.mean(finite_flux))
    med_val = float(np.median(finite_flux))
    std_val = float(np.std(finite_flux))
    var_val = float(np.var(finite_flux))
    min_val = float(np.min(finite_flux))
    max_val = float(np.max(finite_flux))

    if std_val > 1e-15 and len(finite_flux) >= 3:
        skew_val = float(skew(finite_flux, bias=False))
        kurt_val = float(kurtosis(finite_flux, bias=False))
    else:
        skew_val = 0.0
        kurt_val = 0.0

    pct_vals = np.percentile(finite_flux, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    mad_val = float(1.4826 * np.median(np.abs(finite_flux - med_val)))
    iqr_val = float(pct_vals[5] - pct_vals[3])
    amp_val = float(max_val - min_val)
    p95_p05_val = float(pct_vals[7] - pct_vals[1])

    depth_est, dur_est, snr_est = _estimate_transit_metrics(lc)

    return {
        "flux_mean": mean_val,
        "flux_median": med_val,
        "flux_std": std_val,
        "flux_var": var_val,
        "flux_min": min_val,
        "flux_max": max_val,
        "flux_skew": skew_val,
        "flux_kurtosis": kurt_val,
        "flux_p01": float(pct_vals[0]),
        "flux_p05": float(pct_vals[1]),
        "flux_p10": float(pct_vals[2]),
        "flux_p25": float(pct_vals[3]),
        "flux_p50": float(pct_vals[4]),
        "flux_p75": float(pct_vals[5]),
        "flux_p90": float(pct_vals[6]),
        "flux_p95": float(pct_vals[7]),
        "flux_p99": float(pct_vals[8]),
        "flux_mad": mad_val,
        "flux_iqr": iqr_val,
        "flux_amplitude": amp_val,
        "flux_p95_p05_range": p95_p05_val,
        "transit_depth_est": depth_est,
        "transit_duration_est": dur_est,
        "snr_est": snr_est,
        "missing_data_fraction": missing_frac,
        "num_observations": float(n_obs),
    }


def _extract_single_row_features(task: tuple[dict[str, Any], Path]) -> dict[str, Any] | None:
    """Worker-safe helper to extract features for one processed observation row."""
    row, project_root = task
    npz_path = Path(str(row["processed_npz_path"]))
    if not npz_path.is_absolute():
        npz_path = project_root / npz_path
    if not npz_path.exists():
        logger.warning("Skipping missing processed file: %s", npz_path)
        return None

    prov_path = Path(str(row.get("provenance_json_path", "")))
    if prov_path and not prov_path.is_absolute():
        prov_path = project_root / prov_path

    eph: Ephemeris | None = None
    if prov_path and prov_path.exists():
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        if prov.get("ephemeris"):
            eph = Ephemeris(**prov["ephemeris"])

    with np.load(npz_path) as arrs:
        lc = LightCurveData(
            mission=str(row["mission"]),
            target_id=str(row["target_id"]),
            raw_time=arrs["raw_time"],
            raw_flux=arrs["raw_flux"],
            ephemeris=eph,
        )
        lc.time = arrs["time"]
        lc.flux = arrs["flux"]
        if "folded_phase" in arrs and "folded_flux" in arrs:
            lc.folded_phase = arrs["folded_phase"]
            lc.folded_flux = arrs["folded_flux"]

    raw_n = int(row.get("raw_num_cadences") or len(lc.raw_time))
    removed_missing = int(row.get("removed_missing_cadences") or 0)
    missing_frac = float(removed_missing / raw_n) if raw_n > 0 else 0.0

    feats = extract_lightcurve_features(
        lc,
        missing_data_fraction=missing_frac,
        num_observations=int(len(lc.flux)),
    )
    return {
        "run_id": str(row["run_id"]),
        "mission": str(row["mission"]),
        "target_id": str(row["target_id"]),
        "planet_id": str(row.get("planet_id", "")),
        "quarter": row.get("quarter", ""),
        "sector": row.get("sector", ""),
        "binary_label": row.get("binary_label", pd.NA),
        "processed_npz_path": str(row["processed_npz_path"]),
        **feats,
    }


def extract_features_from_processing_run(
    config: PipelineConfig,
    processing_run_dir: str | Path,
    show_progress: bool = True,
    workers: int = 1,
) -> pd.DataFrame:
    """Build a feature table from all successful products in a preprocessing run directory."""
    run_dir = Path(processing_run_dir)
    index_path = run_dir / "processing_index.csv"
    if not index_path.exists():
        raise FileNotFoundError(f"processing_index.csv not found in {run_dir}")

    index_df = pd.read_csv(index_path)
    success_df = index_df[index_df["status"] == "success"].copy()
    tasks = [(row, config.project_root) for row in success_df.to_dict(orient="records")]

    effective_workers = max(1, int(workers))
    if effective_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(effective_workers, len(tasks))) as pool:
            results = list(
                tqdm(
                    pool.map(_extract_single_row_features, tasks, chunksize=32),
                    total=len(tasks),
                    desc="Extracting features",
                    unit="obs",
                    disable=not show_progress,
                )
            )
    else:
        results = [
            _extract_single_row_features(t)
            for t in tqdm(tasks, desc="Extracting features", unit="obs", disable=not show_progress)
        ]

    rows = [r for r in results if r is not None]
    return pd.DataFrame(rows)


def _extract_direct_from_fits_task(task: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Worker-safe helper: preprocess one FITS across its KOIs in memory and return feature rows."""
    from dataclasses import replace as dc_replace
    from exoplanet_pipeline.preprocessing.lightcurve_data import load_lightcurve_from_fits
    from exoplanet_pipeline.preprocessing.pipeline import PreprocessingPipeline

    (
        pre_cfg,
        run_id,
        mission,
        flux_column,
        fits_path,
        tid,
        ephemerides,
        fallback_quarter,
        fallback_sector,
    ) = task
    # Resampling is unnecessary for tabular XGBoost statistics and skipping it saves time.
    xgb_pre_cfg = dc_replace(
        pre_cfg,
        resampling=dc_replace(pre_cfg.resampling, enabled=False),
    )
    pipeline = PreprocessingPipeline(xgb_pre_cfg)

    try:
        base_lc = load_lightcurve_from_fits(
            fits_path=fits_path,
            mission=mission,
            target_id=tid,
            flux_column=flux_column,
            ephemeris=None,
        )
    except Exception as exc:
        logger.error("Failed loading FITS %s for direct feature extraction: %s", fits_path, exc)
        return []

    out_rows: list[dict[str, Any]] = []
    for eph in ephemerides:
        pid_tag = eph.planet_id if (eph is not None and eph.planet_id) else "star"
        lc = LightCurveData(
            mission=base_lc.mission,
            target_id=base_lc.target_id,
            raw_time=base_lc.raw_time,
            raw_flux=base_lc.raw_flux,
            raw_flux_err=base_lc.raw_flux_err,
            raw_quality=base_lc.raw_quality,
            raw_cadenceno=base_lc.raw_cadenceno,
            quarter=base_lc.quarter,
            sector=base_lc.sector,
            campaign=base_lc.campaign,
            source_fits_path=base_lc.source_fits_path,
            ephemeris=eph,
        )
        try:
            pipeline.process_lightcurve(lc)
            feats = extract_lightcurve_features(lc)
            out_rows.append(
                {
                    "run_id": run_id,
                    "mission": mission,
                    "target_id": tid,
                    "planet_id": pid_tag,
                    "quarter": lc.quarter if lc.quarter is not None else fallback_quarter,
                    "sector": lc.sector if lc.sector is not None else fallback_sector,
                    "binary_label": eph.binary_label if (eph is not None and eph.binary_label is not None) else pd.NA,
                    "processed_npz_path": "",
                    **feats,
                }
            )
        except Exception as exc:
            logger.error("Feature extraction failed for %s (%s): %s", fits_path, pid_tag, exc)
    return out_rows


def extract_features_directly_from_manifest(
    config: PipelineConfig,
    input_catalog_path: str | Path,
    mission: str = "Kepler",
    manifest_path: str | Path | None = None,
    limit: int | None = None,
    show_progress: bool = True,
    workers: int = 1,
) -> pd.DataFrame:
    """Extract XGBoost features directly from raw FITS files in memory without saving intermediate .npz files."""
    from exoplanet_pipeline.acquisition.dataset_ingestor import ingest_from_settings
    from exoplanet_pipeline.storage.manifest import DownloadManifest

    run_id = config.generate_run_id(prefix=f"direct_feat_{mission.lower()}")
    effective_manifest_path = (
        Path(manifest_path)
        if manifest_path is not None
        else (config.paths["manifests_dir"] / f"{mission.lower()}_manifest.csv")
    )
    manifest_df = DownloadManifest(effective_manifest_path).to_dataframe()
    valid_rows = manifest_df[
        manifest_df["download_status"].isin(["downloaded", "skipped_existing"])
    ].copy()

    ingested = ingest_from_settings(input_catalog_path, config.settings, mission=mission)
    cat = ingested.catalog_df
    ephemeris_by_target: dict[str, list[Ephemeris]] = {}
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

    valid_rows = valid_rows[valid_rows["target_id"].isin(ephemeris_by_target.keys())].copy()
    if limit is not None and limit > 0:
        limited_tids = list(dict.fromkeys(valid_rows["target_id"].tolist()))[:limit]
        valid_rows = valid_rows[valid_rows["target_id"].isin(limited_tids)].copy()

    mission_cfg = config.download.get_mission(mission)
    tasks: list[tuple[Any, ...]] = []
    for row in valid_rows.to_dict(orient="records"):
        tid = str(row["target_id"])
        fits_path = Path(str(row["file_path"]))
        if not fits_path.is_absolute():
            fits_path = config.project_root / fits_path
        tasks.append(
            (
                config.preprocessing,
                run_id,
                mission,
                mission_cfg.flux_column,
                fits_path,
                tid,
                ephemeris_by_target[tid],
                row.get("quarter", ""),
                row.get("sector", ""),
            )
        )

    effective_workers = max(1, int(workers))
    if effective_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(effective_workers, len(tasks))) as pool:
            nested = list(
                tqdm(
                    pool.map(_extract_direct_from_fits_task, tasks, chunksize=32),
                    total=len(tasks),
                    desc=f"Extracting {mission} features",
                    unit="fits",
                    disable=not show_progress,
                )
            )
    else:
        nested = [
            _extract_direct_from_fits_task(t)
            for t in tqdm(tasks, desc=f"Extracting {mission} features", unit="fits", disable=not show_progress)
        ]

    rows = [r for sublist in nested for r in sublist]
    return pd.DataFrame(rows)


def save_feature_table(df: pd.DataFrame, output_dir: str | Path, stem: str = "features") -> dict[str, Path]:
    """Save feature matrix in both CSV and Parquet formats."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{stem}.csv"
    parquet_path = out / f"{stem}.parquet"

    atomic_write_csv(df, csv_path)
    df.to_parquet(parquet_path, index=False)
    return {"csv": csv_path, "parquet": parquet_path}

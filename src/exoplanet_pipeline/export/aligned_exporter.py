"""Export unsplit, cross-mission-aligned feature and 2000-bin light-curve CSV tables.

Mirrors the exact schema and preprocessing conventions of Tess_excel_folder/
(tess_features.csv and tess_lightcurves.csv) so Kepler training data aligns 1-to-1
with TESS evaluation data without performing a train/val/test split.
"""

from __future__ import annotations

import csv
import tempfile
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from tqdm import tqdm

from exoplanet_pipeline.acquisition.dataset_ingestor import ingest_from_settings
from exoplanet_pipeline.config import PipelineConfig
from exoplanet_pipeline.logging_config import get_logger
from exoplanet_pipeline.preprocessing.lightcurve_data import load_lightcurve_from_fits
from exoplanet_pipeline.preprocessing.missing_values import handle_missing_values
from exoplanet_pipeline.preprocessing.normalization import normalize_flux
from exoplanet_pipeline.preprocessing.quality_filter import filter_quality
from exoplanet_pipeline.storage.manifest import DownloadManifest

logger = get_logger(__name__)

NUM_LIGHTCURVE_BINS = 2000

ALIGNED_FEATURE_COLUMNS: tuple[str, ...] = (
    "Mean",
    "Median",
    "Std",
    "Variance",
    "Minimum",
    "Maximum",
    "Range",
    "Skewness",
    "Kurtosis",
    "Percentile_5",
    "Percentile_25",
    "Percentile_75",
    "Percentile_95",
    "MAD",
    "RMS",
)


@dataclass
class AlignedExportResult:
    """Summary of an unsplit cross-mission aligned CSV export."""

    mission: str
    total_rows: int
    unique_targets: int
    positive_rows: int
    negative_rows: int
    failed_files: int
    features_csv: Path
    lightcurves_csv: Path


def _bin_lightcurve_nan_preserving(
    time: np.ndarray,
    flux: np.ndarray,
    num_bins: int = NUM_LIGHTCURVE_BINS,
) -> tuple[np.ndarray, float]:
    """Uniformly bin time-domain flux into num_bins, keeping empty gap bins as NaN."""
    t_min = float(time[0])
    t_max = float(time[-1])
    if t_max <= t_min or len(time) < 2:
        arr = np.full(num_bins, np.nan, dtype=np.float64)
        return arr, 1.0

    edges = np.linspace(t_min, t_max, num_bins + 1)
    # Clamp rightmost point into the final bin
    bin_idx = np.clip(np.searchsorted(edges, time, side="right") - 1, 0, num_bins - 1)
    sums = np.bincount(bin_idx, weights=flux, minlength=num_bins)
    counts = np.bincount(bin_idx, minlength=num_bins)

    binned = np.full(num_bins, np.nan, dtype=np.float64)
    occupied = counts > 0
    binned[occupied] = sums[occupied] / counts[occupied]
    missing_fraction = float(np.sum(~occupied) / num_bins)
    return binned, missing_fraction


def _compute_aligned_stats(flux: np.ndarray) -> dict[str, float]:
    """Compute the exact 15 flux statistics used in tess_features.csv."""
    med = float(np.median(flux))
    mean = float(np.mean(flux))
    std = float(np.std(flux))
    var = float(np.var(flux))
    f_min = float(np.min(flux))
    f_max = float(np.max(flux))
    f_range = float(f_max - f_min)
    skew_val = float(skew(flux)) if (std > 1e-15 and len(flux) >= 3) else 0.0
    kurt_val = float(kurtosis(flux)) if (std > 1e-15 and len(flux) >= 4) else 0.0
    p5, p25, p75, p95 = np.percentile(flux, [5, 25, 75, 95])
    mad_unscaled = float(np.median(np.abs(flux - med)))
    rms = float(np.sqrt(np.mean((flux - med) ** 2)))
    return {
        "Mean": mean,
        "Median": med,
        "Std": std,
        "Variance": var,
        "Minimum": f_min,
        "Maximum": f_max,
        "Range": f_range,
        "Skewness": skew_val,
        "Kurtosis": kurt_val,
        "Percentile_5": float(p5),
        "Percentile_25": float(p25),
        "Percentile_75": float(p75),
        "Percentile_95": float(p95),
        "MAD": mad_unscaled,
        "RMS": rms,
    }


def _process_aligned_fits_task(task: tuple[Any, ...]) -> tuple[list[Any], list[Any]] | None:
    """Worker-safe function converting one FITS file into aligned feature + lightcurve rows."""
    (
        fits_path,
        mission,
        tid,
        label,
        flux_column,
        qf_cfg,
        mv_cfg,
        norm_cfg,
        num_bins,
        fallback_obs_tag,
    ) = task
    try:
        lc = load_lightcurve_from_fits(
            fits_path=fits_path,
            mission=mission,
            target_id=tid,
            flux_column=flux_column,
            ephemeris=None,
        )
        original_points = int(len(lc.raw_time))
        filter_quality(lc, qf_cfg)
        handle_missing_values(lc, mv_cfg)
        if len(lc.time) < 10:
            return None

        order = np.argsort(lc.time)
        lc.time = lc.time[order]
        lc.flux = lc.flux[order]
        normalize_flux(lc, norm_cfg)

        time_arr = np.asarray(lc.time, dtype=np.float64)
        flux_arr = np.asarray(lc.flux, dtype=np.float64)
        duration_days = float(time_arr[-1] - time_arr[0])
        diffs = np.diff(time_arr)
        pos_diffs = diffs[diffs > 0]
        cadence_days = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else float("nan")

        binned_flux, missing_frac = _bin_lightcurve_nan_preserving(time_arr, flux_arr, num_bins=num_bins)
        stats = _compute_aligned_stats(flux_arr)

        id_prefix = "KIC" if mission.strip().lower() == "kepler" else "TIC"
        obs_num = (
            lc.quarter
            if mission.strip().lower() == "kepler" and lc.quarter is not None
            else lc.sector
            if lc.sector is not None
            else fallback_obs_tag
        )
        meta_prefix = [
            f"{id_prefix}_{tid}",
            mission,
            obs_num,
            original_points,
            round(duration_days, 8),
            round(cadence_days, 8) if np.isfinite(cadence_days) else "",
            round(missing_frac, 4),
            Path(fits_path).name,
        ]

        feat_vals = [round(stats[col], 8) for col in ALIGNED_FEATURE_COLUMNS]
        lc_vals = ["" if not np.isfinite(v) else round(float(v), 8) for v in binned_flux]

        return ([*meta_prefix, *feat_vals, int(label)], [*meta_prefix, *lc_vals, int(label)])
    except Exception as exc:
        logger.warning("Aligned export skipped %s (target=%s): %s", fits_path, tid, exc)
        return None


def export_aligned_unsplit_dataset(
    config: PipelineConfig,
    input_catalog_path: str | Path,
    output_dir: str | Path,
    mission: str = "Kepler",
    manifest_path: str | Path | None = None,
    num_bins: int = NUM_LIGHTCURVE_BINS,
    workers: int = 8,
    limit: int | None = None,
    show_progress: bool = True,
) -> AlignedExportResult:
    """Export unsplit <mission>_features.csv and <mission>_lightcurves.csv matching TESS schema."""
    mission_norm = mission.strip().lower()
    is_kepler = mission_norm == "kepler"
    id_col = "KIC_ID" if is_kepler else "TIC_ID"
    obs_col = "Quarter" if is_kepler else "Sector"

    ingested = ingest_from_settings(input_catalog_path, config.settings, mission=mission)
    cat = ingested.catalog_df
    cat = cat[cat["target_id"].notna() & cat["binary_label"].isin([0, 1])].copy()
    if cat.empty:
        raise ValueError("No binary-labeled targets found in input catalog")

    # One label per star/FITS: positive (1) if star hosts any CONFIRMED planet, else negative (0)
    star_labels: dict[str, int] = (
        cat.groupby(cat["target_id"].astype(str))["binary_label"]
        .max()
        .astype(int)
        .to_dict()
    )

    eff_manifest = (
        Path(manifest_path)
        if manifest_path is not None
        else (config.paths["manifests_dir"] / f"{mission_norm}_manifest.csv")
    )
    manifest_df = DownloadManifest(eff_manifest).to_dataframe()
    valid_rows = manifest_df[
        manifest_df["download_status"].isin(["downloaded", "skipped_existing"])
        & manifest_df["target_id"].astype(str).isin(star_labels.keys())
    ].copy()
    if limit is not None and limit > 0:
        keep_tids = list(dict.fromkeys(valid_rows["target_id"].astype(str).tolist()))[:limit]
        valid_rows = valid_rows[valid_rows["target_id"].astype(str).isin(keep_tids)].copy()

    valid_rows = valid_rows.sort_values(["target_id", "product_filename"]).reset_index(drop=True)
    mission_cfg = config.download.get_mission(mission)
    norm_cfg = config.preprocessing.normalization
    # Enforce median normalization (Median = 1.0) matching Tess_excel_folder
    from dataclasses import replace as dc_replace
    aligned_norm_cfg = dc_replace(norm_cfg, enabled=True, method="median", center_at_zero=False)

    tasks: list[tuple[Any, ...]] = []
    for row in valid_rows.to_dict(orient="records"):
        tid = str(row["target_id"])
        fits_path = Path(str(row["file_path"]))
        if not fits_path.is_absolute():
            fits_path = config.project_root / fits_path
        fallback_obs = row.get("quarter") if is_kepler else row.get("sector")
        tasks.append(
            (
                fits_path,
                mission,
                tid,
                star_labels[tid],
                mission_cfg.flux_column,
                config.preprocessing.quality_filter,
                config.preprocessing.missing_values,
                aligned_norm_cfg,
                num_bins,
                fallback_obs,
            )
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_path = out_dir / f"{mission_norm}_features.csv"
    lc_path = out_dir / f"{mission_norm}_lightcurves.csv"

    meta_headers = [
        id_col,
        "Mission",
        obs_col,
        "Original_Points",
        "Duration_Days",
        "Cadence_Days",
        "Missing_Fraction",
        "Source_File",
    ]
    feat_headers = [*meta_headers, *ALIGNED_FEATURE_COLUMNS, "Label"]
    flux_headers = [f"Flux_{i}" for i in range(1, num_bins + 1)]
    lc_headers = [*meta_headers, *flux_headers, "Label"]

    fd_f, tmp_f_name = tempfile.mkstemp(prefix=".feat_", suffix=".tmp", dir=out_dir)
    fd_l, tmp_l_name = tempfile.mkstemp(prefix=".lc_", suffix=".tmp", dir=out_dir)
    os.close(fd_f)
    os.close(fd_l)
    tmp_f = Path(tmp_f_name)
    tmp_l = Path(tmp_l_name)

    total_rows = 0
    pos_rows = 0
    neg_rows = 0
    failed = 0
    seen_targets: set[str] = set()

    effective_workers = max(1, int(workers))
    try:
        with tmp_f.open("w", newline="", encoding="utf-8") as fh_f, tmp_l.open(
            "w", newline="", encoding="utf-8"
        ) as fh_l:
            writer_f = csv.writer(fh_f)
            writer_l = csv.writer(fh_l)
            writer_f.writerow(feat_headers)
            writer_l.writerow(lc_headers)

            if effective_workers > 1 and len(tasks) > 1:
                with ProcessPoolExecutor(max_workers=min(effective_workers, len(tasks))) as pool:
                    iterator = tqdm(
                        pool.map(_process_aligned_fits_task, tasks, chunksize=32),
                        total=len(tasks),
                        desc=f"Exporting aligned {mission}",
                        unit="fits",
                        disable=not show_progress,
                    )
                    for res in iterator:
                        if res is None:
                            failed += 1
                            continue
                        f_row, l_row = res
                        writer_f.writerow(f_row)
                        writer_l.writerow(l_row)
                        total_rows += 1
                        seen_targets.add(str(f_row[0]))
                        if f_row[-1] == 1:
                            pos_rows += 1
                        else:
                            neg_rows += 1
            else:
                for task in tqdm(
                    tasks,
                    desc=f"Exporting aligned {mission}",
                    unit="fits",
                    disable=not show_progress,
                ):
                    res = _process_aligned_fits_task(task)
                    if res is None:
                        failed += 1
                        continue
                    f_row, l_row = res
                    writer_f.writerow(f_row)
                    writer_l.writerow(l_row)
                    total_rows += 1
                    seen_targets.add(str(f_row[0]))
                    if f_row[-1] == 1:
                        pos_rows += 1
                    else:
                        neg_rows += 1

        os.replace(tmp_f, feat_path)
        os.replace(tmp_l, lc_path)
    finally:
        tmp_f.unlink(missing_ok=True)
        tmp_l.unlink(missing_ok=True)

    logger.info(
        "Exported unsplit aligned %s tables: rows=%d (targets=%d, pos=%d, neg=%d, failed=%d) -> %s",
        mission,
        total_rows,
        len(seen_targets),
        pos_rows,
        neg_rows,
        failed,
        out_dir,
    )
    return AlignedExportResult(
        mission=mission,
        total_rows=total_rows,
        unique_targets=len(seen_targets),
        positive_rows=pos_rows,
        negative_rows=neg_rows,
        failed_files=failed,
        features_csv=feat_path,
        lightcurves_csv=lc_path,
    )

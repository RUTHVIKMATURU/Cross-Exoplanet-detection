"""Detrend, clip flares, normalize, and extract mission-invariant features from lightcurve CSVs."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from tqdm import tqdm

NORMALIZED_FEATURE_COLUMNS: tuple[str, ...] = (
    "z_mean",
    "z_std",
    "z_min",
    "z_max",
    "z_p01",
    "z_p05",
    "z_p25",
    "z_p75",
    "z_p95",
    "z_p99",
    "frac_dip_2_5",
    "frac_dip_4_0",
    "frac_flare_3_0",
    "tail_asym",
    "max_box_snr",
    "dip_clusters",
)


def _extract_single_curve(
    row: np.ndarray,
    window_length: int = 101,
    polyorder: int = 2,
    upper_sigma: float = 4.0,
) -> list[float]:
    """Detrend one 1D flux curve, clip upward spikes, and extract robust z-score features."""
    n = len(row)
    idx = np.arange(n)
    valid = np.isfinite(row)
    if int(valid.sum()) < 50:
        return [float("nan")] * len(NORMALIZED_FEATURE_COLUMNS)

    interp = row.astype(np.float64, copy=False)
    if not valid.all():
        interp = np.interp(idx, idx[valid], interp[valid])

    eff_win = min(window_length, n if n % 2 == 1 else n - 1)
    if eff_win <= polyorder:
        eff_win = polyorder + 3 if (polyorder + 3) % 2 == 1 else polyorder + 2

    if n > eff_win:
        trend = savgol_filter(interp, window_length=eff_win, polyorder=polyorder)
        flat = interp / np.where(np.abs(trend) > 1e-6, trend, 1.0)
    else:
        flat = interp

    fv = flat[valid]
    med1 = float(np.median(fv))
    mad1 = 1.4826 * float(np.median(np.abs(fv - med1))) + 1e-9
    fv_clip = fv[fv <= med1 + upper_sigma * mad1]
    if len(fv_clip) < 20:
        fv_clip = fv

    med2 = float(np.median(fv_clip))
    mad2 = 1.4826 * float(np.median(np.abs(fv_clip - med2))) + 1e-9
    z = (fv_clip - med2) / mad2

    z_full = np.clip((flat - med2) / mad2, -20.0, 20.0)
    z_full[~valid] = 0.0

    best_box_snr = 0.0
    for w in (3, 6, 12):
        if len(z_full) >= w:
            kernel = np.ones(w, dtype=np.float64) / np.sqrt(w)
            conv = np.convolve(z_full, kernel, mode="valid")
            best_box_snr = max(best_box_snr, float(-np.min(conv)))

    p01, p05, p25, p75, p95, p99 = np.percentile(z, [1, 5, 25, 75, 95, 99])
    dip_mask = z_full < -2.5
    clusters = int(np.sum(dip_mask[1:] & ~dip_mask[:-1]) + (1 if dip_mask[0] else 0))

    return [
        float(np.mean(z)),
        float(np.std(z)),
        float(np.min(z)),
        float(np.max(z)),
        float(p01),
        float(p05),
        float(p25),
        float(p75),
        float(p95),
        float(p99),
        float(np.mean(z < -2.5)),
        float(np.mean(z < -4.0)),
        float(np.mean(z > 3.0)),
        float(abs(p01) / (abs(p99) + 1e-9)),
        float(best_box_snr),
        float(clusters),
    ]


def _process_chunk_worker(args: tuple[np.ndarray, int, int, float]) -> np.ndarray:
    arr, window_length, polyorder, upper_sigma = args
    rows = [_extract_single_curve(arr[i], window_length, polyorder, upper_sigma) for i in range(len(arr))]
    return np.asarray(rows, dtype=np.float64)


def process_lightcurves_csv(
    input_csv: str | Path,
    output_csv: str | Path,
    window_length: int = 101,
    polyorder: int = 2,
    upper_sigma: float = 4.0,
    chunk_size: int = 4000,
    workers: int = 8,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Stream-process a large lightcurves CSV into detrended, normalized features CSV."""
    in_path = Path(input_csv)
    out_path = Path(output_csv)
    if not in_path.exists():
        raise FileNotFoundError(in_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header_cols = list(pd.read_csv(in_path, nrows=0).columns)
    flux_cols = [c for c in header_cols if c.startswith("Flux_")]
    if not flux_cols:
        raise KeyError(f"No Flux_* columns found in {in_path}")
    meta_cols = [c for c in header_cols if c not in flux_cols and c != "Label"]
    has_label = "Label" in header_cols

    fd, tmp_name = tempfile.mkstemp(prefix=".norm_feat_", suffix=".tmp", dir=out_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)

    total_rows = 0
    first_chunk = True
    eff_workers = max(1, int(workers))

    try:
        reader = pd.read_csv(in_path, chunksize=chunk_size)
        for chunk in tqdm(reader, desc=f"Detrending {in_path.name}", unit="chunk", disable=not show_progress):
            arr = chunk[flux_cols].to_numpy(dtype=np.float64)
            n_chunk = len(arr)
            if eff_workers > 1 and n_chunk >= 200:
                sub_size = max(50, int(np.ceil(n_chunk / eff_workers)))
                slices = [arr[i : i + sub_size] for i in range(0, n_chunk, sub_size)]
                tasks = [(s, window_length, polyorder, upper_sigma) for s in slices]
                with ProcessPoolExecutor(max_workers=min(eff_workers, len(slices))) as pool:
                    feat_mat = np.vstack(list(pool.map(_process_chunk_worker, tasks)))
            else:
                feat_mat = _process_chunk_worker((arr, window_length, polyorder, upper_sigma))

            feat_df = pd.DataFrame(feat_mat, columns=list(NORMALIZED_FEATURE_COLUMNS), index=chunk.index)
            parts = [chunk[meta_cols].reset_index(drop=True), feat_df.reset_index(drop=True)]
            if has_label:
                parts.append(chunk[["Label"]].reset_index(drop=True))
            out_chunk = pd.concat(parts, axis=1)

            out_chunk.to_csv(tmp_path, mode="w" if first_chunk else "a", header=first_chunk, index=False)
            first_chunk = False
            total_rows += n_chunk

        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    return {
        "input_csv": str(in_path),
        "output_csv": str(out_path),
        "total_rows": total_rows,
        "num_features": len(NORMALIZED_FEATURE_COLUMNS),
        "feature_columns": list(NORMALIZED_FEATURE_COLUMNS),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detrend and robustly normalize lightcurves CSV into XGBoost-ready features."
    )
    parser.add_argument("--input", required=True, help="Input lightcurves CSV (e.g., Kepler_excel_folder/kepler_lightcurves.csv).")
    parser.add_argument("--output", required=True, help="Output features CSV path.")
    parser.add_argument("--window-length", type=int, default=101, help="Savitzky-Golay odd window length.")
    parser.add_argument("--polyorder", type=int, default=2, help="Savitzky-Golay polynomial order.")
    parser.add_argument("--upper-sigma", type=float, default=4.0, help="Asymmetric upward cosmic-ray clip threshold.")
    parser.add_argument("--chunk-size", type=int, default=4000, help="CSV streaming chunk size.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = process_lightcurves_csv(
        input_csv=args.input,
        output_csv=args.output,
        window_length=args.window_length,
        polyorder=args.polyorder,
        upper_sigma=args.upper_sigma,
        chunk_size=args.chunk_size,
        workers=args.workers,
        show_progress=not args.no_progress,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

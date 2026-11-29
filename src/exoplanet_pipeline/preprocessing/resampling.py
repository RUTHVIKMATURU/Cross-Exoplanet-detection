"""Fixed-length resampling (binning / interpolation) with full-quarter downsampling guard."""

from __future__ import annotations

import numpy as np

from exoplanet_pipeline.config import ResamplingConfig
from exoplanet_pipeline.preprocessing.lightcurve_data import LightCurveData


def resample_series(
    coord: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray | None,
    sequence_length: int,
    method: str = "bin",
    coord_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Resample a 1D (coord, flux) curve onto a uniform fixed-length grid."""
    if len(coord) < 2:
        raise ValueError("Cannot resample a series with fewer than 2 finite points")

    order = np.argsort(coord)
    x = np.asarray(coord[order], dtype=float)
    y = np.asarray(flux[order], dtype=float)
    y_err = None if flux_err is None else np.asarray(flux_err[order], dtype=float)

    x_min, x_max = coord_range if coord_range is not None else (float(x[0]), float(x[-1]))
    if x_max <= x_min:
        raise ValueError(f"Invalid resampling coordinate range [{x_min}, {x_max}]")

    if method == "interpolate":
        # Collapse duplicate timestamps/phases cleanly before np.interp
        unique_x, inverse = np.unique(x, return_inverse=True)
        if len(unique_x) < len(x):
            unique_y = np.zeros(len(unique_x), dtype=float)
            counts = np.bincount(inverse)
            np.add.at(unique_y, inverse, y)
            unique_y /= counts
            x_interp, y_interp = unique_x, unique_y
        else:
            x_interp, y_interp = x, y

        grid = np.linspace(x_min, x_max, sequence_length)
        out_y = np.interp(grid, x_interp, y_interp)
        out_err = None
        if y_err is not None and np.all(np.isfinite(y_err)):
            if len(unique_x) < len(x):
                unique_err = np.zeros(len(unique_x), dtype=float)
                np.add.at(unique_err, inverse, y_err)
                unique_err /= counts
                out_err = np.interp(grid, unique_x, unique_err)
            else:
                out_err = np.interp(grid, x, y_err)
        return grid, out_y, out_err

    if method == "bin":
        edges = np.linspace(x_min, x_max, sequence_length + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bin_indices = np.searchsorted(edges[1:-1], x, side="right")

        sums = np.bincount(bin_indices, weights=y, minlength=sequence_length)
        counts = np.bincount(bin_indices, minlength=sequence_length)

        out_y = np.full(sequence_length, np.nan, dtype=float)
        occupied = counts > 0
        out_y[occupied] = sums[occupied] / counts[occupied]

        if not np.all(occupied):
            if not np.any(occupied):
                raise ValueError("All resampling bins are empty")
            out_y = np.interp(centers, centers[occupied], out_y[occupied])

        out_err = None
        if y_err is not None and np.any(np.isfinite(y_err)):
            safe_err = np.where(np.isfinite(y_err), y_err, 0.0)
            err_sq_sum = np.bincount(bin_indices, weights=safe_err**2, minlength=sequence_length)
            out_err = np.full(sequence_length, np.nan, dtype=float)
            out_err[occupied] = np.sqrt(err_sq_sum[occupied]) / counts[occupied]
            if not np.all(occupied):
                out_err = np.interp(centers, centers[occupied], out_err[occupied])

        return centers, out_y, out_err

    raise ValueError(f"Unsupported resampling method '{method}'")


def resample_lightcurve(
    lc: LightCurveData,
    config: ResamplingConfig | None = None,
    allow_full_quarter: bool = False,
) -> LightCurveData:
    """Convert a phase-folded or transit-windowed light curve to a fixed sequence length.

    Protects against blindly downsampling an entire multi-week Kepler quarter into 1024 points.
    """
    cfg = config or ResamplingConfig(enabled=True)
    if not cfg.enabled:
        lc.applied_steps.append({"step": "resampling", "enabled": False})
        return lc

    if lc.folded_phase is not None and lc.folded_flux is not None:
        coord = lc.folded_phase
        flux = lc.folded_flux
        flux_err = lc.folded_flux_err
        domain = "phase"
        coord_range = None
    else:
        time_span = float(np.max(lc.time) - np.min(lc.time)) if len(lc.time) >= 2 else 0.0
        if cfg.guard_full_quarter_downsample and not allow_full_quarter and time_span > 10.0:
            raise ValueError(
                f"Refusing to blindly downsample a {time_span:.1f}-day un-folded light curve "
                f"to {cfg.sequence_length} points (guard_full_quarter_downsample=True). "
                "Enable phase_folding or extract a transit window first."
            )
        coord = lc.time
        flux = lc.flux
        flux_err = lc.flux_err
        domain = "time"
        coord_range = None

    grid, resampled_flux, resampled_err = resample_series(
        coord=coord,
        flux=flux,
        flux_err=flux_err,
        sequence_length=cfg.sequence_length,
        method=cfg.method,
        coord_range=coord_range,
    )
    lc.resampled_coord = grid
    lc.resampled_flux = resampled_flux
    lc.resampled_flux_err = resampled_err
    lc.resampled_domain = domain

    lc.applied_steps.append(
        {
            "step": "resampling",
            "enabled": True,
            "method": cfg.method,
            "sequence_length": cfg.sequence_length,
            "domain": domain,
        }
    )
    return lc

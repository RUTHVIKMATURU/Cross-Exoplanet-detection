"""Light-curve detrending (Savitzky-Golay and Lightkurve flatten) with transit protection."""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from exoplanet_pipeline.config import DetrendingConfig
from exoplanet_pipeline.logging_config import get_logger
from exoplanet_pipeline.preprocessing.lightcurve_data import LightCurveData
from exoplanet_pipeline.preprocessing.outlier_removal import compute_transit_mask

logger = get_logger(__name__)


def _split_contiguous_segments(time: np.ndarray, break_tolerance: int) -> list[slice]:
    """Split sorted timestamps into contiguous slices separated by large time gaps."""
    if len(time) == 0:
        return []
    diffs = np.diff(time)
    positive_diffs = diffs[diffs > 0]
    if len(positive_diffs) == 0:
        return [slice(0, len(time))]
    median_dt = float(np.median(positive_diffs))
    gap_threshold = max(median_dt * max(break_tolerance, 1), 1e-9)
    split_indices = np.where(diffs > gap_threshold)[0] + 1
    boundaries = [0, *split_indices.tolist(), len(time)]
    return [slice(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]


def _savgol_detrend_array(
    time: np.ndarray,
    flux: np.ndarray,
    window_length: int,
    polyorder: int,
    break_tolerance: int,
    transit_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate smooth stellar trend per contiguous segment while interpolating over transits."""
    trend = np.ones_like(flux, dtype=float)
    baseline_med = float(np.median(flux)) if len(flux) > 0 else 1.0
    if not np.isfinite(baseline_med) or baseline_med == 0.0:
        baseline_med = 1.0

    for seg in _split_contiguous_segments(time, break_tolerance):
        seg_time = time[seg]
        seg_flux = flux[seg]
        seg_mask = transit_mask[seg]
        n_seg = len(seg_flux)

        if n_seg <= polyorder + 2:
            seg_med = float(np.median(seg_flux))
            trend[seg] = seg_med if np.isfinite(seg_med) and seg_med != 0.0 else baseline_med
            continue

        # Replace in-transit points with linear interpolation from out-of-transit neighbors
        # before fitting Savitzky-Golay so transit dips do not bias the trend downward.
        work_flux = seg_flux.copy()
        oot = ~seg_mask
        if np.any(seg_mask) and np.sum(oot) >= 2:
            work_flux[seg_mask] = np.interp(seg_time[seg_mask], seg_time[oot], seg_flux[oot])

        eff_win = min(window_length, n_seg if n_seg % 2 == 1 else n_seg - 1)
        if eff_win <= polyorder:
            eff_win = polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3
        if eff_win > n_seg:
            seg_med = float(np.median(work_flux))
            trend[seg] = seg_med if np.isfinite(seg_med) and seg_med != 0.0 else baseline_med
            continue

        seg_trend = savgol_filter(work_flux, window_length=eff_win, polyorder=polyorder, mode="interp")
        trend[seg] = seg_trend

    safe_trend = np.where(np.isfinite(trend) & (np.abs(trend) > 1e-12), trend, baseline_med)
    detrended = flux / safe_trend
    return detrended, safe_trend


def detrend_lightcurve(
    lc: LightCurveData,
    config: DetrendingConfig | None = None,
) -> LightCurveData:
    """Remove low-frequency stellar variability while preserving transit signals."""
    cfg = config or DetrendingConfig()
    if not cfg.enabled:
        lc.applied_steps.append({"step": "detrending", "enabled": False})
        return lc

    if len(lc.time) < 5:
        lc.applied_steps.append({"step": "detrending", "enabled": True, "skipped": True, "reason": "too_few_points"})
        return lc

    # Ensure monotonic time ordering before segment splitting / filtering
    order = np.argsort(lc.time)
    if not np.array_equal(order, np.arange(len(lc.time))):
        lc.time = lc.time[order]
        lc.flux = lc.flux[order]
        if lc.flux_err is not None:
            lc.flux_err = lc.flux_err[order]
        if lc.quality is not None:
            lc.quality = lc.quality[order]
        if lc.cadenceno is not None:
            lc.cadenceno = lc.cadenceno[order]

    transit_mask = (
        compute_transit_mask(lc.time, lc.ephemeris)
        if cfg.mask_transits
        else np.zeros(len(lc.time), dtype=bool)
    )

    if cfg.method == "lightkurve_flatten":
        try:
            import lightkurve as lk

            lk_lc = lk.LightCurve(time=lc.time, flux=lc.flux, flux_err=lc.flux_err)
            eff_win = min(cfg.window_length, len(lc.time) if len(lc.time) % 2 == 1 else len(lc.time) - 1)
            eff_win = max(eff_win, cfg.polyorder + 2 + ((cfg.polyorder + 2 + 1) % 2))
            flat_lc, trend_lc = lk_lc.flatten(
                window_length=eff_win,
                polyorder=cfg.polyorder,
                break_tolerance=cfg.break_tolerance,
                niters=cfg.niters,
                sigma=cfg.sigma,
                mask=transit_mask if np.any(transit_mask) else None,
                return_trend=True,
            )
            detrended_flux = np.asarray(flat_lc.flux.value, dtype=float)
            trend_arr = np.asarray(trend_lc.flux.value, dtype=float)
        except Exception as exc:
            logger.warning("lightkurve.flatten failed (%s); falling back to savgol", exc)
            detrended_flux, trend_arr = _savgol_detrend_array(
                time=lc.time,
                flux=lc.flux,
                window_length=cfg.window_length,
                polyorder=cfg.polyorder,
                break_tolerance=cfg.break_tolerance,
                transit_mask=transit_mask,
            )
    else:
        detrended_flux, trend_arr = _savgol_detrend_array(
            time=lc.time,
            flux=lc.flux,
            window_length=cfg.window_length,
            polyorder=cfg.polyorder,
            break_tolerance=cfg.break_tolerance,
            transit_mask=transit_mask,
        )

    lc.flux = detrended_flux
    if lc.flux_err is not None:
        safe_trend = np.where(np.isfinite(trend_arr) & (np.abs(trend_arr) > 1e-12), np.abs(trend_arr), 1.0)
        lc.flux_err = lc.flux_err / safe_trend

    lc.applied_steps.append(
        {
            "step": "detrending",
            "enabled": True,
            "method": cfg.method,
            "window_length": cfg.window_length,
            "polyorder": cfg.polyorder,
            "break_tolerance": cfg.break_tolerance,
            "mask_transits": cfg.mask_transits,
            "masked_cadences": int(np.sum(transit_mask)),
        }
    )
    return lc

"""Transit-preserving robust outlier detection and removal."""

from __future__ import annotations

import numpy as np

from exoplanet_pipeline.config import OutlierRemovalConfig
from exoplanet_pipeline.preprocessing.lightcurve_data import Ephemeris, LightCurveData


def compute_transit_mask(
    time: np.ndarray,
    ephemeris: Ephemeris | None,
    duration_margin_factor: float = 1.5,
) -> np.ndarray:
    """Return a boolean mask that is True for cadences inside known transit windows."""
    if ephemeris is None or not ephemeris.has_valid_ephemeris:
        return np.zeros(len(time), dtype=bool)

    period = float(ephemeris.orbital_period)  # type: ignore[arg-type]
    t0 = float(ephemeris.transit_epoch)  # type: ignore[arg-type]
    dur_days = (
        float(ephemeris.transit_duration_days)
        if ephemeris.transit_duration_days is not None and np.isfinite(ephemeris.transit_duration_days) and ephemeris.transit_duration_days > 0
        else 0.05 * period
    )
    half_phase_window = min(0.25, 0.5 * (dur_days * duration_margin_factor) / period)
    phase = ((time - t0 + 0.5 * period) % period) / period - 0.5
    return np.abs(phase) <= half_phase_window


def remove_outliers(
    lc: LightCurveData,
    config: OutlierRemovalConfig | None = None,
) -> LightCurveData:
    """Detect and remove flux outliers while protecting genuine downward transit dips.

    By default (sigma_lower=None), only upward spikes (cosmic rays / flares) are clipped.
    When ephemeris is available, in-transit cadences are always protected from downward clipping.
    """
    cfg = config or OutlierRemovalConfig()
    if not cfg.enabled:
        lc.applied_steps.append({"step": "outlier_removal", "enabled": False})
        return lc

    before = len(lc.time)
    if before < 5:
        lc.stats["removed_outlier_cadences"] = 0
        lc.applied_steps.append({"step": "outlier_removal", "enabled": True, "removed_count": 0})
        return lc

    keep = np.ones(before, dtype=bool)
    in_transit = compute_transit_mask(lc.time, lc.ephemeris)

    for _ in range(cfg.max_iters):
        active_flux = lc.flux[keep]
        if len(active_flux) < 5:
            break
        median_val = float(np.median(active_flux))
        if cfg.method == "mad":
            mad = float(np.median(np.abs(active_flux - median_val)))
            scale = 1.4826 * mad
        else:
            # Robust hybrid: prefer MAD-scaled std, fallback to std when MAD == 0
            mad = float(np.median(np.abs(active_flux - median_val)))
            scale = 1.4826 * mad if mad > 0 else float(np.std(active_flux))

        if not np.isfinite(scale) or scale <= 0.0:
            break

        iter_keep = keep.copy()
        if cfg.sigma_upper is not None:
            iter_keep &= (lc.flux - median_val) <= (cfg.sigma_upper * scale)
        if cfg.sigma_lower is not None:
            below_limit = (median_val - lc.flux) > (cfg.sigma_lower * scale)
            # Protect known transit dips from being flagged as downward outliers
            iter_keep &= ~(below_limit & ~in_transit)

        if np.array_equal(iter_keep, keep):
            break
        keep = iter_keep

    lc.apply_mask(keep)
    removed = int(before - len(lc.time))
    lc.stats["removed_outlier_cadences"] = removed
    lc.applied_steps.append(
        {
            "step": "outlier_removal",
            "enabled": True,
            "method": cfg.method,
            "sigma_upper": cfg.sigma_upper,
            "sigma_lower": cfg.sigma_lower,
            "removed_count": removed,
            "remaining_count": int(len(lc.time)),
        }
    )
    return lc

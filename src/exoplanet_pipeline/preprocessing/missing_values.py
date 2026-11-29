"""Missing and non-finite timestamp/flux filtering with explicit removal accounting."""

from __future__ import annotations

import numpy as np

from exoplanet_pipeline.config import MissingValuesConfig
from exoplanet_pipeline.preprocessing.lightcurve_data import LightCurveData


def handle_missing_values(
    lc: LightCurveData,
    config: MissingValuesConfig | None = None,
) -> LightCurveData:
    """Remove invalid timestamps and flux values (NaN, Inf, optional non-positive flux)."""
    cfg = config or MissingValuesConfig()
    if not cfg.enabled:
        lc.applied_steps.append({"step": "missing_values", "enabled": False})
        return lc

    before = len(lc.time)
    keep = np.ones(before, dtype=bool)

    invalid_time = np.zeros(before, dtype=bool)
    invalid_flux = np.zeros(before, dtype=bool)

    if cfg.drop_nan_time:
        invalid_time |= np.isnan(lc.time)
    if cfg.drop_inf:
        invalid_time |= ~np.isfinite(lc.time)

    if cfg.drop_nan_flux:
        invalid_flux |= np.isnan(lc.flux)
    if cfg.drop_inf:
        invalid_flux |= ~np.isfinite(lc.flux)
    if cfg.drop_nonpositive_flux:
        invalid_flux |= lc.flux <= 0.0

    keep &= ~(invalid_time | invalid_flux)
    lc.apply_mask(keep)

    removed_total = int(before - len(lc.time))
    lc.stats["removed_missing_cadences"] = removed_total
    lc.stats["removed_invalid_time_cadences"] = int(np.sum(invalid_time))
    lc.stats["removed_invalid_flux_cadences"] = int(np.sum(invalid_flux))
    lc.applied_steps.append(
        {
            "step": "missing_values",
            "enabled": True,
            "removed_count": removed_total,
            "invalid_time_count": int(np.sum(invalid_time)),
            "invalid_flux_count": int(np.sum(invalid_flux)),
            "remaining_count": int(len(lc.time)),
        }
    )
    return lc

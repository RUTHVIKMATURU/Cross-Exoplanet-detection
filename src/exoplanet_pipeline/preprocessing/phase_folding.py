"""Phase folding module that preserves the original time-domain light curve separately."""

from __future__ import annotations

import numpy as np

from exoplanet_pipeline.config import PhaseFoldingConfig
from exoplanet_pipeline.preprocessing.lightcurve_data import LightCurveData


def fold_lightcurve(
    lc: LightCurveData,
    config: PhaseFoldingConfig | None = None,
) -> LightCurveData:
    """Fold light curve on orbital period and transit epoch without overwriting time-domain arrays.

    Folded outputs are stored on lc.folded_phase, lc.folded_flux, and lc.folded_flux_err.
    """
    cfg = config or PhaseFoldingConfig(enabled=True)
    if not cfg.enabled:
        lc.applied_steps.append({"step": "phase_folding", "enabled": False})
        return lc

    if lc.ephemeris is None or not lc.ephemeris.has_valid_ephemeris:
        lc.stats["phase_folded"] = False
        lc.applied_steps.append(
            {
                "step": "phase_folding",
                "enabled": True,
                "skipped": True,
                "reason": "missing_ephemeris",
            }
        )
        return lc

    period = float(lc.ephemeris.orbital_period)  # type: ignore[arg-type]
    t0 = float(lc.ephemeris.transit_epoch)  # type: ignore[arg-type]

    if cfg.normalize_phase:
        phase = ((lc.time - t0 + 0.5 * period) % period) / period - 0.5
        low, high = cfg.phase_range
    else:
        phase = ((lc.time - t0 + 0.5 * period) % period) - 0.5 * period
        low, high = cfg.phase_range[0] * period, cfg.phase_range[1] * period

    in_range = (phase >= low) & (phase <= high)
    phase = phase[in_range]
    folded_flux = lc.flux[in_range]
    folded_err = None if lc.flux_err is None else lc.flux_err[in_range]

    order = np.argsort(phase)
    lc.folded_phase = phase[order]
    lc.folded_flux = folded_flux[order]
    lc.folded_flux_err = None if folded_err is None else folded_err[order]
    lc.stats["phase_folded"] = True

    lc.applied_steps.append(
        {
            "step": "phase_folding",
            "enabled": True,
            "orbital_period": period,
            "transit_epoch": t0,
            "normalize_phase": cfg.normalize_phase,
            "phase_range": list(cfg.phase_range),
            "folded_points": int(len(lc.folded_phase)),
        }
    )
    return lc

"""Flux normalization strategies storing exact scaling parameters without touching raw flux."""

from __future__ import annotations

import numpy as np

from exoplanet_pipeline.config import NormalizationConfig
from exoplanet_pipeline.preprocessing.lightcurve_data import LightCurveData


def normalize_flux(
    lc: LightCurveData,
    config: NormalizationConfig | None = None,
) -> LightCurveData:
    """Normalize working flux array and record exact normalization parameters."""
    cfg = config or NormalizationConfig()
    if not cfg.enabled:
        lc.applied_steps.append({"step": "normalization", "enabled": False})
        return lc

    if len(lc.flux) == 0:
        lc.applied_steps.append({"step": "normalization", "enabled": True, "skipped": True, "reason": "empty"})
        return lc

    flux = lc.flux.astype(float)
    if cfg.method == "median":
        center = float(np.median(flux))
        scale = center if np.isfinite(center) and abs(center) > 1e-12 else 1.0
        norm_flux = flux / scale
        if cfg.center_at_zero:
            norm_flux = norm_flux - 1.0
        shift_applied = 1.0 if cfg.center_at_zero else 0.0
    elif cfg.method == "robust":
        center = float(np.median(flux))
        mad = float(np.median(np.abs(flux - center)))
        scale = 1.4826 * mad
        if not np.isfinite(scale) or scale <= 1e-12:
            std_val = float(np.std(flux))
            scale = std_val if np.isfinite(std_val) and std_val > 1e-12 else 1.0
        norm_flux = (flux - center) / scale
        shift_applied = 0.0
    elif cfg.method == "standard":
        center = float(np.mean(flux))
        std_val = float(np.std(flux))
        scale = std_val if np.isfinite(std_val) and std_val > 1e-12 else 1.0
        norm_flux = (flux - center) / scale
        shift_applied = 0.0
    else:  # pragma: no cover - validated in config
        raise ValueError(f"Unsupported normalization method: {cfg.method}")

    lc.flux = norm_flux
    if lc.flux_err is not None:
        lc.flux_err = lc.flux_err / abs(scale)

    params = {
        "method": cfg.method,
        "center": center,
        "scale": scale,
        "center_at_zero": cfg.center_at_zero,
        "shift_applied": shift_applied,
    }
    lc.normalization_params = params
    lc.applied_steps.append({"step": "normalization", "enabled": True, **params})
    return lc

"""Configurable Kepler/TESS quality flag filtering preserving original cadence metadata."""

from __future__ import annotations

import numpy as np

from exoplanet_pipeline.config import QualityFilterConfig
from exoplanet_pipeline.preprocessing.lightcurve_data import LightCurveData

# Fallback bitmasks matching Lightkurve's KeplerQualityFlags & TessQualityFlags
_KEPLER_FALLBACK_MASKS = {
    "none": 0,
    "default": 1130799,
    "hard": 1664431,
    "hardest": 2096639,
}
_TESS_FALLBACK_MASKS = {
    "none": 0,
    "default": 175,
    "hard": 7407,
    "hardest": 32767,
}


def resolve_quality_bitmask(mission: str, bitmask_spec: str | int) -> int:
    """Resolve a named or integer quality bitmask for Kepler or TESS."""
    if isinstance(bitmask_spec, int):
        return bitmask_spec
    spec = str(bitmask_spec).strip().lower()
    if spec.isdigit():
        return int(spec)

    mission_norm = mission.strip().lower()
    try:
        from lightkurve.utils import KeplerQualityFlags, TessQualityFlags

        flags_cls = KeplerQualityFlags if mission_norm == "kepler" else TessQualityFlags
        mapping = {
            "none": 0,
            "default": int(flags_cls.DEFAULT_BITMASK),
            "hard": int(flags_cls.HARD_BITMASK),
            "hardest": int(flags_cls.HARDEST_BITMASK),
        }
        if spec in mapping:
            return mapping[spec]
    except ImportError:
        pass

    fallback = _KEPLER_FALLBACK_MASKS if mission_norm == "kepler" else _TESS_FALLBACK_MASKS
    if spec not in fallback:
        raise ValueError(f"Unsupported quality bitmask '{bitmask_spec}' for mission '{mission}'")
    return fallback[spec]


def filter_quality(
    lc: LightCurveData,
    config: QualityFilterConfig | None = None,
) -> LightCurveData:
    """Filter cadences flagged by Kepler/TESS quality bits without mutating raw arrays."""
    cfg = config or QualityFilterConfig()
    if not cfg.enabled:
        lc.applied_steps.append({"step": "quality_filter", "enabled": False})
        return lc

    if lc.quality is None:
        lc.stats["removed_quality_cadences"] = 0
        lc.applied_steps.append(
            {
                "step": "quality_filter",
                "enabled": True,
                "skipped": True,
                "reason": "no_quality_array",
            }
        )
        return lc

    bitmask_spec = cfg.kepler_bitmask if lc.mission.lower() == "kepler" else cfg.tess_bitmask
    bitmask = resolve_quality_bitmask(lc.mission, bitmask_spec)

    before = len(lc.time)
    if bitmask == 0:
        keep_mask = np.ones(before, dtype=bool)
    else:
        keep_mask = (lc.quality & bitmask) == 0

    lc.apply_mask(keep_mask)
    removed = int(before - len(lc.time))
    lc.stats["removed_quality_cadences"] = removed
    lc.applied_steps.append(
        {
            "step": "quality_filter",
            "enabled": True,
            "bitmask_spec": bitmask_spec,
            "bitmask_value": bitmask,
            "removed_count": removed,
            "remaining_count": int(len(lc.time)),
        }
    )
    return lc

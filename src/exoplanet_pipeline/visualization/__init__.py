"""Light-curve and dataset diagnostic plotting utilities."""

from __future__ import annotations

from typing import Any

__all__ = [
    "plot_class_distribution",
    "plot_detrended_lightcurve",
    "plot_flux_distribution",
    "plot_length_distribution",
    "plot_normalized_lightcurve",
    "plot_phase_folded_lightcurve",
    "plot_quality_filtered_lightcurve",
    "plot_quarter_distribution",
    "plot_raw_lightcurve",
    "plot_raw_vs_processed_comparison",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from exoplanet_pipeline.visualization import lightcurve_plotter

        return getattr(lightcurve_plotter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

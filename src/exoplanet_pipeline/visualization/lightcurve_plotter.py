"""Diagnostic and comparison plotting utilities for raw and processed light curves."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib
matplotlib.use("Agg")  # Headless-safe backend for scripts, Windows CLI, and CI
import matplotlib.pyplot as plt
import numpy as np

from exoplanet_pipeline.preprocessing.lightcurve_data import LightCurveData


def _save_and_close(fig: plt.Figure, output_path: str | Path, dpi: int = 150) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def _finite_xy(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def plot_raw_lightcurve(lc: LightCurveData, output_path: str | Path) -> Path:
    """Plot untouched raw time-domain flux."""
    x, y = _finite_xy(lc.raw_time, lc.raw_flux)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.scatter(x, y, s=4, alpha=0.65, color="#1f77b4", edgecolors="none")
    ax.set_title(f"{lc.mission} {lc.target_id} — Raw Light Curve")
    ax.set_xlabel("Time [BKJD / BTJD]")
    ax.set_ylabel("Raw Flux")
    ax.grid(alpha=0.25)
    return _save_and_close(fig, output_path)


def plot_quality_filtered_lightcurve(lc: LightCurveData, output_path: str | Path) -> Path:
    """Plot raw vs. quality-filtered time-domain flux."""
    fig, ax = plt.subplots(figsize=(10, 3.8))
    rx, ry = _finite_xy(lc.raw_time, lc.raw_flux)
    fx, fy = _finite_xy(lc.time, lc.flux)
    ax.scatter(rx, ry, s=5, alpha=0.25, color="#999999", label="Raw cadences", edgecolors="none")
    ax.scatter(fx, fy, s=5, alpha=0.75, color="#2ca02c", label="Retained cadences", edgecolors="none")
    ax.set_title(f"{lc.mission} {lc.target_id} — Quality-Filtered Light Curve")
    ax.set_xlabel("Time [days]")
    ax.set_ylabel("Flux")
    ax.legend(loc="best", markerscale=2)
    ax.grid(alpha=0.25)
    return _save_and_close(fig, output_path)


def plot_detrended_lightcurve(lc: LightCurveData, output_path: str | Path) -> Path:
    """Plot detrended light curve."""
    x, y = _finite_xy(lc.time, lc.flux)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.scatter(x, y, s=4, alpha=0.65, color="#ff7f0e", edgecolors="none")
    ax.axhline(float(np.median(y)) if len(y) else 1.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_title(f"{lc.mission} {lc.target_id} — Detrended Light Curve")
    ax.set_xlabel("Time [days]")
    ax.set_ylabel("Detrended Flux")
    ax.grid(alpha=0.25)
    return _save_and_close(fig, output_path)


def plot_normalized_lightcurve(lc: LightCurveData, output_path: str | Path) -> Path:
    """Plot normalized light curve with normalization method in subtitle."""
    x, y = _finite_xy(lc.time, lc.flux)
    method = lc.normalization_params.get("method", "none")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.scatter(x, y, s=4, alpha=0.65, color="#9467bd", edgecolors="none")
    ax.set_title(f"{lc.mission} {lc.target_id} — Normalized Light Curve (method={method})")
    ax.set_xlabel("Time [days]")
    ax.set_ylabel("Normalized Flux")
    ax.grid(alpha=0.25)
    return _save_and_close(fig, output_path)


def plot_phase_folded_lightcurve(lc: LightCurveData, output_path: str | Path) -> Path:
    """Plot phase-folded light curve (and resampled overlay when available)."""
    fig, ax = plt.subplots(figsize=(9, 4.0))
    if lc.folded_phase is not None and lc.folded_flux is not None:
        fx, fy = _finite_xy(lc.folded_phase, lc.folded_flux)
        ax.scatter(fx, fy, s=4, alpha=0.35, color="#1f77b4", label="Folded cadences", edgecolors="none")
    if lc.resampled_coord is not None and lc.resampled_flux is not None and lc.resampled_domain == "phase":
        ax.plot(lc.resampled_coord, lc.resampled_flux, color="#d62728", linewidth=1.5, label="Binned/Resampled")
    ax.axvline(0.0, color="#444444", linestyle=":", linewidth=1.0)
    ax.set_title(f"{lc.mission} {lc.target_id} — Phase-Folded Light Curve")
    ax.set_xlabel("Orbital Phase")
    ax.set_ylabel("Normalized Flux")
    if lc.folded_phase is not None:
        ax.legend(loc="best")
    ax.grid(alpha=0.25)
    return _save_and_close(fig, output_path)


def plot_flux_distribution(lc: LightCurveData, output_path: str | Path) -> Path:
    """Compare raw vs. processed flux histograms."""
    _, ry = _finite_xy(lc.raw_time, lc.raw_flux)
    _, py = _finite_xy(lc.time, lc.flux)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].hist(ry, bins=50, color="#1f77b4", alpha=0.8)
    axes[0].set_title(f"{lc.target_id} — Raw Flux Distribution")
    axes[0].set_xlabel("Raw Flux")
    axes[0].set_ylabel("Count")

    axes[1].hist(py, bins=50, color="#2ca02c", alpha=0.8)
    axes[1].set_title(f"{lc.target_id} — Processed Flux Distribution")
    axes[1].set_xlabel("Processed Flux")
    axes[1].set_ylabel("Count")
    return _save_and_close(fig, output_path)


def plot_raw_vs_processed_comparison(lc: LightCurveData, output_path: str | Path) -> Path:
    """Multi-panel comparison of raw, processed time-domain, and optional phase-folded light curves."""
    has_folded = lc.folded_phase is not None and lc.folded_flux is not None
    nrows = 3 if has_folded else 2
    fig, axes = plt.subplots(nrows, 1, figsize=(11, 3.2 * nrows))

    rx, ry = _finite_xy(lc.raw_time, lc.raw_flux)
    axes[0].scatter(rx, ry, s=4, alpha=0.6, color="#1f77b4", edgecolors="none")
    axes[0].set_title(f"{lc.mission} {lc.target_id} — Raw Observation ({len(rx)} finite cadences)")
    axes[0].set_ylabel("Raw Flux")
    axes[0].grid(alpha=0.25)

    px, py = _finite_xy(lc.time, lc.flux)
    axes[1].scatter(px, py, s=4, alpha=0.65, color="#2ca02c", edgecolors="none")
    axes[1].set_title(f"Processed Time-Domain ({len(px)} cadences)")
    axes[1].set_xlabel("Time [days]")
    axes[1].set_ylabel("Processed Flux")
    axes[1].grid(alpha=0.25)

    if has_folded and lc.folded_phase is not None and lc.folded_flux is not None:
        fx, fy = _finite_xy(lc.folded_phase, lc.folded_flux)
        axes[2].scatter(fx, fy, s=4, alpha=0.4, color="#9467bd", edgecolors="none")
        if lc.resampled_coord is not None and lc.resampled_flux is not None and lc.resampled_domain == "phase":
            axes[2].plot(lc.resampled_coord, lc.resampled_flux, color="#d62728", linewidth=1.4)
        axes[2].set_title("Phase-Folded Transit View")
        axes[2].set_xlabel("Phase")
        axes[2].set_ylabel("Flux")
        axes[2].grid(alpha=0.25)

    return _save_and_close(fig, output_path)


def plot_class_distribution(class_counts: Mapping[str, int], output_path: str | Path, title: str = "Class Distribution") -> Path:
    """Bar chart of planet disposition / binary label counts."""
    labels = list(class_counts.keys())
    counts = [int(class_counts[k]) for k in labels]
    fig, ax = plt.subplots(figsize=(7, 4.0))
    bars = ax.bar(labels, counts, color=["#2ca02c", "#d62728", "#ff7f0e", "#7f7f7f"][: len(labels)])
    ax.set_title(title)
    ax.set_ylabel("Number of Records")
    ax.bar_label(bars, padding=3)
    ax.grid(axis="y", alpha=0.25)
    return _save_and_close(fig, output_path)


def plot_length_distribution(lengths: Sequence[int], output_path: str | Path, title: str = "Light-Curve Length Distribution") -> Path:
    """Histogram of light-curve cadence lengths."""
    arr = np.asarray(list(lengths), dtype=float)
    fig, ax = plt.subplots(figsize=(8, 4.0))
    if len(arr) > 0:
        ax.hist(arr, bins=min(30, max(5, int(np.sqrt(len(arr))))), color="#1f77b4", alpha=0.85, edgecolor="white")
        ax.axvline(float(np.median(arr)), color="#d62728", linestyle="--", label=f"Median: {np.median(arr):.0f}")
        ax.legend(loc="best")
    ax.set_title(title)
    ax.set_xlabel("Number of Cadences")
    ax.set_ylabel("Number of Observations")
    ax.grid(alpha=0.25)
    return _save_and_close(fig, output_path)


def plot_quarter_distribution(
    quarter_counts: Mapping[str, int],
    output_path: str | Path,
    mission: str = "Kepler",
) -> Path:
    """Bar chart of observations per Kepler quarter or TESS sector."""
    keys = list(quarter_counts.keys())
    vals = [int(quarter_counts[k]) for k in keys]
    fig, ax = plt.subplots(figsize=(10, 4.0))
    ax.bar(keys, vals, color="#17becf", edgecolor="#0f5f66")
    unit = "Quarter" if mission.lower() == "kepler" else "Sector"
    ax.set_title(f"{mission} Observations per {unit}")
    ax.set_xlabel(unit)
    ax.set_ylabel("FITS Product Count")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.25)
    return _save_and_close(fig, output_path)

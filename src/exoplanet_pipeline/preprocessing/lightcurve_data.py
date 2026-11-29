"""Shared light-curve data container preserving raw arrays alongside processed outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Ephemeris:
    """Optional transit ephemeris used for transit masking and phase folding."""

    orbital_period: float | None = None
    transit_epoch: float | None = None
    transit_duration_days: float | None = None
    planet_id: str | None = None
    binary_label: int | None = None

    @property
    def has_valid_ephemeris(self) -> bool:
        return (
            self.orbital_period is not None
            and self.transit_epoch is not None
            and np.isfinite(self.orbital_period)
            and np.isfinite(self.transit_epoch)
            and self.orbital_period > 0.0
        )


@dataclass
class LightCurveData:
    """Holds untouched raw FITS arrays plus independently processed time-domain and folded products."""

    mission: str
    target_id: str
    raw_time: np.ndarray
    raw_flux: np.ndarray
    raw_flux_err: np.ndarray | None = None
    raw_quality: np.ndarray | None = None
    raw_cadenceno: np.ndarray | None = None
    source_fits_path: str | None = None
    quarter: int | None = None
    sector: int | None = None
    campaign: int | None = None
    ephemeris: Ephemeris | None = None

    # Working time-domain arrays (copied from raw; raw_* arrays are never mutated)
    time: np.ndarray = field(init=False)
    flux: np.ndarray = field(init=False)
    flux_err: np.ndarray | None = field(init=False)
    quality: np.ndarray | None = field(init=False)
    cadenceno: np.ndarray | None = field(init=False)

    # Separate phase-folded and resampled outputs
    folded_phase: np.ndarray | None = None
    folded_flux: np.ndarray | None = None
    folded_flux_err: np.ndarray | None = None
    resampled_coord: np.ndarray | None = None
    resampled_flux: np.ndarray | None = None
    resampled_flux_err: np.ndarray | None = None
    resampled_domain: str | None = None

    # Provenance & tracking
    applied_steps: list[dict[str, Any]] = field(default_factory=list)
    normalization_params: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.raw_time = np.asarray(self.raw_time, dtype=float)
        self.raw_flux = np.asarray(self.raw_flux, dtype=float)
        self.raw_flux_err = None if self.raw_flux_err is None else np.asarray(self.raw_flux_err, dtype=float)
        self.raw_quality = None if self.raw_quality is None else np.asarray(self.raw_quality, dtype=np.int64)
        self.raw_cadenceno = None if self.raw_cadenceno is None else np.asarray(self.raw_cadenceno, dtype=np.int64)

        self.raw_time.setflags(write=False)
        self.raw_flux.setflags(write=False)
        if self.raw_flux_err is not None:
            self.raw_flux_err.setflags(write=False)
        if self.raw_quality is not None:
            self.raw_quality.setflags(write=False)
        if self.raw_cadenceno is not None:
            self.raw_cadenceno.setflags(write=False)

        self.time = self.raw_time.copy()
        self.flux = self.raw_flux.copy()
        self.flux_err = None if self.raw_flux_err is None else self.raw_flux_err.copy()
        self.quality = None if self.raw_quality is None else self.raw_quality.copy()
        self.cadenceno = None if self.raw_cadenceno is None else self.raw_cadenceno.copy()
        self.stats["raw_num_cadences"] = int(len(self.raw_time))

    def apply_mask(self, mask: np.ndarray) -> None:
        """Apply a boolean keep-mask consistently to all working time-domain arrays."""
        mask_arr = np.asarray(mask, dtype=bool)
        self.time = self.time[mask_arr]
        self.flux = self.flux[mask_arr]
        if self.flux_err is not None:
            self.flux_err = self.flux_err[mask_arr]
        if self.quality is not None:
            self.quality = self.quality[mask_arr]
        if self.cadenceno is not None:
            self.cadenceno = self.cadenceno[mask_arr]


def load_lightcurve_from_fits(
    fits_path: str | Path,
    mission: str,
    target_id: str,
    flux_column: str = "pdcsap_flux",
    ephemeris: Ephemeris | None = None,
) -> LightCurveData:
    """Read a raw Kepler/TESS FITS light curve without modifying the source file."""
    from astropy.io import fits

    path = Path(fits_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw FITS file not found: {path}")

    with fits.open(path, memmap=False) as hdul:
        primary_hdr = hdul[0].header
        quarter = primary_hdr.get("QUARTER")
        sector = primary_hdr.get("SECTOR")
        campaign = primary_hdr.get("CAMPAIGN")

        lc_hdu = None
        for hdu in hdul[1:]:
            if getattr(hdu, "data", None) is not None and hasattr(hdu.data, "names"):
                names_upper = {n.upper() for n in (hdu.data.names or [])}
                if "TIME" in names_upper:
                    lc_hdu = hdu
                    break
        if lc_hdu is None:
            raise ValueError(f"No light-curve binary table with TIME found in {path}")

        data = lc_hdu.data
        col_map = {name.lower(): name for name in (data.names or [])}
        time_arr = np.asarray(data[col_map["time"]], dtype=float)

        flux_key = flux_column.lower()
        if flux_key not in col_map:
            for fallback in ("pdcsap_flux", "sap_flux", "flux"):
                if fallback in col_map:
                    flux_key = fallback
                    break
            else:
                raise KeyError(f"Requested flux column '{flux_column}' not found in {path}")

        flux_arr = np.asarray(data[col_map[flux_key]], dtype=float)

        err_key = f"{flux_key}_err"
        flux_err_arr = (
            np.asarray(data[col_map[err_key]], dtype=float)
            if err_key in col_map
            else (np.asarray(data[col_map["flux_err"]], dtype=float) if "flux_err" in col_map else None)
        )
        quality_arr = (
            np.asarray(data[col_map["quality"]], dtype=np.int64)
            if "quality" in col_map
            else (np.asarray(data[col_map["sap_quality"]], dtype=np.int64) if "sap_quality" in col_map else None)
        )
        cadence_arr = np.asarray(data[col_map["cadenceno"]], dtype=np.int64) if "cadenceno" in col_map else None

    return LightCurveData(
        mission=mission,
        target_id=str(target_id),
        raw_time=time_arr,
        raw_flux=flux_arr,
        raw_flux_err=flux_err_arr,
        raw_quality=quality_arr,
        raw_cadenceno=cadence_arr,
        source_fits_path=str(path),
        quarter=int(quarter) if quarter is not None and str(quarter).isdigit() else None,
        sector=int(sector) if sector is not None and str(sector).isdigit() else None,
        campaign=int(campaign) if campaign is not None and str(campaign).isdigit() else None,
        ephemeris=ephemeris,
    )

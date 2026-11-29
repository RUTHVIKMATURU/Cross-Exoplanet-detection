"""Offline unit tests for independent preprocessing modules and batch pipeline."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from exoplanet_pipeline.config import (
    DetrendingConfig,
    MissingValuesConfig,
    NormalizationConfig,
    OutlierRemovalConfig,
    PhaseFoldingConfig,
    PreprocessingConfig,
    QualityFilterConfig,
    ResamplingConfig,
    ExportConfig,
    load_config,
)
from exoplanet_pipeline.preprocessing import (
    Ephemeris,
    LightCurveData,
    PreprocessingPipeline,
    detrend_lightcurve,
    filter_quality,
    fold_lightcurve,
    handle_missing_values,
    normalize_flux,
    remove_outliers,
    resample_lightcurve,
    run_preprocessing_batch,
)
from exoplanet_pipeline.storage.manifest import (
    DownloadManifest,
    ManifestRecord,
    build_manifest_key,
    compute_file_hash,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_transit_lc(n_points: int = 2000, period: float = 5.0, t0: float = 132.0, depth: float = 0.01) -> LightCurveData:
    time = np.linspace(130.0, 220.0, n_points)
    # Smooth stellar variability baseline
    stellar_trend = 10000.0 * (1.0 + 0.015 * np.sin(2.0 * np.pi * time / 18.0))
    phase = ((time - t0 + 0.5 * period) % period) / period - 0.5
    in_transit = np.abs(phase) < 0.015
    flux = stellar_trend.copy()
    flux[in_transit] *= (1.0 - depth)
    flux_err = np.full(n_points, 5.0, dtype=float)
    quality = np.zeros(n_points, dtype=np.int64)
    cadenceno = np.arange(1000, 1000 + n_points, dtype=np.int64)
    eph = Ephemeris(orbital_period=period, transit_epoch=t0, transit_duration_days=0.15, planet_id="K00001.01", binary_label=1)
    return LightCurveData(
        mission="Kepler",
        target_id="10797460",
        raw_time=time,
        raw_flux=flux,
        raw_flux_err=flux_err,
        raw_quality=quality,
        raw_cadenceno=cadenceno,
        quarter=1,
        ephemeris=eph,
    )


def test_quality_filter_and_missing_values_preserve_raw_arrays() -> None:
    lc = _make_synthetic_transit_lc(n_points=100)
    raw_flux_copy = lc.raw_flux.copy()

    # Mutate working arrays only via copy-constructed test data
    t = lc.raw_time.copy()
    f = lc.raw_flux.copy()
    q = lc.raw_quality.copy()
    q[5] = 1  # Attitude tweak (Kepler default bitmask includes bit 0)
    f[10] = np.nan
    f[11] = np.inf
    t[12] = np.nan
    lc_dirty = LightCurveData(
        mission="Kepler",
        target_id="10797460",
        raw_time=t,
        raw_flux=f,
        raw_quality=q,
        raw_cadenceno=lc.raw_cadenceno,
    )

    filter_quality(lc_dirty, QualityFilterConfig(enabled=True, kepler_bitmask="default"))
    assert lc_dirty.stats["removed_quality_cadences"] == 1

    handle_missing_values(lc_dirty, MissingValuesConfig(enabled=True))
    assert lc_dirty.stats["removed_missing_cadences"] == 3
    assert len(lc_dirty.time) == 96
    assert len(lc_dirty.raw_time) == 100
    assert np.allclose(lc.raw_flux, raw_flux_copy)


def test_outlier_removal_preserves_transit_dips() -> None:
    lc = _make_synthetic_transit_lc(n_points=500, depth=0.02)
    f = lc.raw_flux.copy()
    # Inject extreme upward cosmic-ray spike
    f[50] = 20000.0
    lc_spike = LightCurveData(
        mission="Kepler",
        target_id="10797460",
        raw_time=lc.raw_time,
        raw_flux=f,
        ephemeris=lc.ephemeris,
    )
    remove_outliers(lc_spike, OutlierRemovalConfig(enabled=True, method="sigma_clip", sigma_upper=4.0, sigma_lower=None))
    assert lc_spike.stats["removed_outlier_cadences"] >= 1
    assert 20000.0 not in lc_spike.flux
    # Transit minimum must still be present
    assert np.min(lc_spike.flux) < 9900.0


def test_savgol_detrending_and_normalization_preserve_transit_depth() -> None:
    lc = _make_synthetic_transit_lc(n_points=1500, period=5.0, t0=132.0, depth=0.01)
    detrend_lightcurve(lc, DetrendingConfig(enabled=True, method="savgol", window_length=201, polyorder=2, mask_transits=True))
    # Out-of-transit should be near 1.0 and transit depth near 0.01
    assert abs(np.median(lc.flux) - 1.0) < 1e-3
    assert abs((1.0 - np.min(lc.flux)) - 0.01) < 2e-3

    normalize_flux(lc, NormalizationConfig(enabled=True, method="median", center_at_zero=False))
    assert lc.normalization_params["method"] == "median"
    assert abs(np.median(lc.flux) - 1.0) < 1e-6

    lc_robust = _make_synthetic_transit_lc(n_points=200)
    normalize_flux(lc_robust, NormalizationConfig(enabled=True, method="robust"))
    assert abs(np.median(lc_robust.flux)) < 1e-6

    lc_std = _make_synthetic_transit_lc(n_points=200)
    normalize_flux(lc_std, NormalizationConfig(enabled=True, method="standard"))
    assert abs(np.mean(lc_std.flux)) < 1e-6
    assert abs(np.std(lc_std.flux) - 1.0) < 1e-6


def test_phase_folding_and_resampling_with_full_quarter_guard() -> None:
    lc = _make_synthetic_transit_lc(n_points=2000, period=5.0, t0=132.0, depth=0.015)

    # Guard must block blind downsampling of an un-folded 90-day quarter
    with pytest.raises(ValueError, match="guard_full_quarter_downsample"):
        resample_lightcurve(lc, ResamplingConfig(enabled=True, method="bin", sequence_length=1024, guard_full_quarter_downsample=True))

    # Missing ephemeris skips phase folding gracefully without crashing
    lc_no_eph = LightCurveData(mission="Kepler", target_id="1001", raw_time=lc.raw_time, raw_flux=lc.raw_flux)
    fold_lightcurve(lc_no_eph, PhaseFoldingConfig(enabled=True))
    assert lc_no_eph.stats["phase_folded"] is False

    # Valid phase folding preserves original time-domain arrays and allows 1024-pt resampling
    detrend_lightcurve(lc, DetrendingConfig(enabled=True, method="savgol", window_length=201, polyorder=2))
    normalize_flux(lc, NormalizationConfig(enabled=True, method="median"))
    fold_lightcurve(lc, PhaseFoldingConfig(enabled=True, normalize_phase=True))
    assert lc.stats["phase_folded"] is True
    assert len(lc.time) == 2000  # Original time-domain preserved
    assert lc.folded_phase is not None
    assert np.min(lc.folded_phase) >= -0.5 and np.max(lc.folded_phase) <= 0.5

    resample_lightcurve(lc, ResamplingConfig(enabled=True, method="bin", sequence_length=1024))
    assert lc.resampled_flux is not None
    assert len(lc.resampled_flux) == 1024
    assert lc.resampled_domain == "phase"
    # Transit dip around phase 0 (middle of 1024-pt grid) should remain visible
    assert np.min(lc.resampled_flux[480:544]) < 0.99


def test_end_to_end_batch_preprocessing_saves_provenance_and_raw(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    for name in ("settings.yaml", "download.yaml", "preprocessing.yaml"):
        shutil.copy2(PROJECT_ROOT / "config" / name, cfg_dir / name)

    cfg = load_config(project_root=tmp_path)
    cfg.ensure_directories()

    # Create synthetic raw FITS file
    fits_rel = Path("data/raw/kepler/10797460/kplr10797460_q1.fits")
    fits_abs = tmp_path / fits_rel
    fits_abs.parent.mkdir(parents=True, exist_ok=True)
    lc = _make_synthetic_transit_lc(n_points=600)
    primary = fits.PrimaryHDU()
    primary.header["QUARTER"] = 1
    hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="TIME", format="D", array=lc.raw_time),
            fits.Column(name="PDCSAP_FLUX", format="E", array=lc.raw_flux.astype(np.float32)),
            fits.Column(name="PDCSAP_FLUX_ERR", format="E", array=lc.raw_flux_err.astype(np.float32)),
            fits.Column(name="QUALITY", format="J", array=lc.raw_quality),
            fits.Column(name="CADENCENO", format="J", array=lc.raw_cadenceno),
        ],
        name="LIGHTCURVE",
    )
    fits.HDUList([primary, hdu]).writeto(fits_abs, overwrite=True)
    raw_hash_before = compute_file_hash(fits_abs)

    # Register in manifest
    manifest = DownloadManifest(cfg.paths["manifests_dir"] / "kepler_manifest.csv")
    manifest.upsert(
        ManifestRecord(
            manifest_key=build_manifest_key("Kepler", "10797460", "obs1", "kplr10797460_q1.fits"),
            mission="Kepler",
            target_id="10797460",
            planet_ids="K00752.01",
            quarter=1,
            observation_id="obs1",
            product_filename="kplr10797460_q1.fits",
            file_path=str(fits_rel).replace("\\", "/"),
            file_hash=raw_hash_before,
            file_size_bytes=fits_abs.stat().st_size,
            num_cadences=600,
            download_status="downloaded",
        )
    )
    manifest.save()

    cat_path = tmp_path / "catalog.csv"
    cat_path.write_text(
        "kepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_duration\n"
        "10797460,K00752.01,CONFIRMED,5.0,132.0,3.6\n",
        encoding="utf-8",
    )

    # Override preprocessing config to enable phase folding + resampling for test
    custom_cfg = load_config(project_root=tmp_path)
    preproc_cfg = PreprocessingConfig(
        version="1.0.0",
        preserve_raw_arrays=True,
        quality_filter=QualityFilterConfig(enabled=True),
        missing_values=MissingValuesConfig(enabled=True),
        outlier_removal=OutlierRemovalConfig(enabled=True),
        detrending=DetrendingConfig(enabled=True, method="savgol", window_length=101, polyorder=2),
        normalization=NormalizationConfig(enabled=True, method="median"),
        phase_folding=PhaseFoldingConfig(enabled=True),
        resampling=ResamplingConfig(enabled=True, method="bin", sequence_length=1024),
        export=ExportConfig(),
    )
    from dataclasses import replace

    custom_cfg = replace(custom_cfg, preprocessing=preproc_cfg)
    summary = run_preprocessing_batch(
        config=custom_cfg,
        mission="Kepler",
        input_catalog_path=cat_path,
        show_progress=False,
    )

    assert summary.products_succeeded == 1
    assert summary.products_failed == 0
    assert compute_file_hash(fits_abs) == raw_hash_before  # Raw FITS untouched

    obs_dir = Path(summary.output_dir) / "observations"
    npz_files = list(obs_dir.glob("*.npz"))
    prov_files = list(obs_dir.glob("*_provenance.json"))
    assert len(npz_files) == 1
    assert len(prov_files) == 1

    with np.load(npz_files[0]) as data:
        assert "raw_time" in data and "raw_flux" in data
        assert "folded_phase" in data and "folded_flux" in data
        assert len(data["resampled_flux"]) == 1024

    prov = json.loads(prov_files[0].read_text(encoding="utf-8"))
    assert prov["processing_version"] == "1.0.0"
    assert prov["source_fits_path"].endswith("kplr10797460_q1.fits")
    assert len(prov["applied_steps"]) == 7

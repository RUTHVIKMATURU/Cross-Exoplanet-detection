"""Offline tests for data validation, quality reporting, and diagnostic visualizations."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from exoplanet_pipeline.config import (
    DetrendingConfig,
    ExportConfig,
    MissingValuesConfig,
    NormalizationConfig,
    OutlierRemovalConfig,
    PhaseFoldingConfig,
    PreprocessingConfig,
    QualityFilterConfig,
    ResamplingConfig,
    load_config,
)
from exoplanet_pipeline.preprocessing import (
    Ephemeris,
    LightCurveData,
    PreprocessingPipeline,
    run_preprocessing_batch,
)
from exoplanet_pipeline.storage.manifest import (
    DownloadManifest,
    ManifestRecord,
    build_manifest_key,
    compute_file_hash,
)
from exoplanet_pipeline.storage.metadata_store import MetadataStore
from exoplanet_pipeline.validation import DataValidator, generate_quality_report
from exoplanet_pipeline.visualization import (
    plot_class_distribution,
    plot_detrended_lightcurve,
    plot_flux_distribution,
    plot_length_distribution,
    plot_normalized_lightcurve,
    plot_phase_folded_lightcurve,
    plot_quality_filtered_lightcurve,
    plot_quarter_distribution,
    plot_raw_lightcurve,
    plot_raw_vs_processed_comparison,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_lc() -> LightCurveData:
    time = np.linspace(130.0, 220.0, 500)
    flux = 1000.0 + 5.0 * np.sin(time / 5.0)
    phase = ((time - 132.0 + 2.5) % 5.0) / 5.0 - 0.5
    flux[np.abs(phase) < 0.02] -= 15.0
    return LightCurveData(
        mission="Kepler",
        target_id="10797460",
        raw_time=time,
        raw_flux=flux,
        raw_quality=np.zeros(500, dtype=np.int64),
        quarter=1,
        ephemeris=Ephemeris(orbital_period=5.0, transit_epoch=132.0, transit_duration_days=0.2),
    )


def test_all_plotter_functions_save_nonempty_pngs(tmp_path: Path) -> None:
    lc = _make_lc()
    pipe = PreprocessingPipeline(
        PreprocessingConfig(
            version="1.0.0",
            preserve_raw_arrays=True,
            quality_filter=QualityFilterConfig(enabled=True),
            missing_values=MissingValuesConfig(enabled=True),
            outlier_removal=OutlierRemovalConfig(enabled=True),
            detrending=DetrendingConfig(enabled=True, method="savgol", window_length=51, polyorder=2),
            normalization=NormalizationConfig(enabled=True, method="median"),
            phase_folding=PhaseFoldingConfig(enabled=True),
            resampling=ResamplingConfig(enabled=True, method="bin", sequence_length=128),
            export=ExportConfig(),
        )
    )
    lc = pipe.process_lightcurve(lc)

    paths = [
        plot_raw_lightcurve(lc, tmp_path / "raw.png"),
        plot_quality_filtered_lightcurve(lc, tmp_path / "qual.png"),
        plot_detrended_lightcurve(lc, tmp_path / "detrend.png"),
        plot_normalized_lightcurve(lc, tmp_path / "norm.png"),
        plot_phase_folded_lightcurve(lc, tmp_path / "fold.png"),
        plot_flux_distribution(lc, tmp_path / "flux_dist.png"),
        plot_raw_vs_processed_comparison(lc, tmp_path / "compare.png"),
        plot_class_distribution({"CONFIRMED": 10, "FALSE POSITIVE": 12}, tmp_path / "class.png"),
        plot_length_distribution([480, 500, 510, 495], tmp_path / "len.png"),
        plot_quarter_distribution({"1": 5, "2": 4}, tmp_path / "quarter.png"),
    ]
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 1000


def test_quality_report_and_validator_detect_issues_and_export_csvs(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    for name in ("settings.yaml", "download.yaml", "preprocessing.yaml"):
        shutil.copy2(PROJECT_ROOT / "config" / name, cfg_dir / name)

    cfg = load_config(project_root=tmp_path)
    cfg.ensure_directories()

    fits_rel = Path("data/raw/kepler/10797460/kplr10797460_q1.fits")
    fits_abs = tmp_path / fits_rel
    fits_abs.parent.mkdir(parents=True, exist_ok=True)
    lc = _make_lc()
    primary = fits.PrimaryHDU()
    primary.header["QUARTER"] = 1
    hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="TIME", format="D", array=lc.raw_time),
            fits.Column(name="PDCSAP_FLUX", format="E", array=lc.raw_flux.astype(np.float32)),
            fits.Column(name="QUALITY", format="J", array=lc.raw_quality),
        ],
        name="LIGHTCURVE",
    )
    fits.HDUList([primary, hdu]).writeto(fits_abs, overwrite=True)
    fhash = compute_file_hash(fits_abs)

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
            file_hash=fhash,
            file_size_bytes=fits_abs.stat().st_size,
            num_cadences=500,
            download_status="downloaded",
        )
    )
    manifest.upsert(
        ManifestRecord(
            manifest_key=build_manifest_key("Kepler", "9999999", "obs_fail", "bad.fits"),
            mission="Kepler",
            target_id="9999999",
            observation_id="obs_fail",
            product_filename="bad.fits",
            download_status="failed",
            error_message="Simulated network failure",
        )
    )
    manifest.save()

    meta_store = MetadataStore(cfg.paths["metadata_dir"], mission="Kepler")
    meta_store.upsert_target({"target_id": "10797460", "target_status": "complete", "num_files_valid": 1})
    meta_store.upsert_target({"target_id": "9999999", "target_status": "failed", "num_files_failed": 1})
    meta_store.save()

    cat_path = tmp_path / "catalog.csv"
    cat_path.write_text(
        "kepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_duration\n"
        "10797460,K00752.01,CONFIRMED,5.0,132.0,4.8\n"
        ",K99999.01,FALSE POSITIVE,3.0,131.0,2.4\n",
        encoding="utf-8",
    )

    custom_cfg = replace(
        cfg,
        preprocessing=PreprocessingConfig(
            version="1.0.0",
            preserve_raw_arrays=True,
            quality_filter=QualityFilterConfig(enabled=True),
            missing_values=MissingValuesConfig(enabled=True),
            outlier_removal=OutlierRemovalConfig(enabled=True),
            detrending=DetrendingConfig(enabled=True, method="savgol", window_length=51, polyorder=2),
            normalization=NormalizationConfig(enabled=True, method="median"),
            phase_folding=PhaseFoldingConfig(enabled=True),
            resampling=ResamplingConfig(enabled=True, method="bin", sequence_length=128),
            export=ExportConfig(),
        ),
    )
    proc_summary = run_preprocessing_batch(
        config=custom_cfg,
        mission="Kepler",
        input_catalog_path=cat_path,
        show_progress=False,
    )

    report = generate_quality_report(
        config=custom_cfg,
        mission="Kepler",
        input_catalog_path=cat_path,
        processing_run_dir=proc_summary.output_dir,
        verify_fits=True,
        generate_plots=True,
        max_lc_plots=1,
    )

    assert report.validation.passed is False  # 1 failed manifest record exists
    assert report.summary["total_input_records"] == 2
    assert report.summary["unresolved_target_mappings"] == 1
    assert report.summary["downloaded_targets"] == 1
    assert report.summary["failed_targets"] == 1
    assert report.summary["num_fits_products"] == 1
    assert report.generated_files["quality_summary_csv"].exists()
    assert report.generated_files["observations_per_quarter_csv"].exists()
    assert report.generated_files["class_distribution_plot"].exists()
    assert report.generated_files["comparison_plot_0"].exists()

    issues_df = pd.read_csv(report.generated_files["validation_issues_csv"])
    assert "download_failed" in set(issues_df["code"])

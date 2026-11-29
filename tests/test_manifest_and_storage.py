"""Offline tests for persistent manifest, FITS verification, duplicate detection, and registry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from exoplanet_pipeline.storage.dataset_registry import DatasetRegistry
from exoplanet_pipeline.storage.manifest import (
    DownloadManifest,
    ManifestRecord,
    build_manifest_key,
    compute_file_hash,
    verify_fits_file,
)
from exoplanet_pipeline.storage.metadata_store import MetadataStore


def _write_synthetic_fits(path: Path, quarter: int = 1, n_points: int = 100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    primary = fits.PrimaryHDU()
    primary.header["QUARTER"] = quarter
    time_col = fits.Column(name="TIME", format="D", array=np.linspace(130.0, 220.0, n_points))
    flux_col = fits.Column(name="PDCSAP_FLUX", format="E", array=np.ones(n_points, dtype=np.float32))
    table_hdu = fits.BinTableHDU.from_columns([time_col, flux_col], name="LIGHTCURVE")
    fits.HDUList([primary, table_hdu]).writeto(path, overwrite=True)
    return path


def test_verify_fits_and_manifest_integrity(tmp_path: Path) -> None:
    fits_path = _write_synthetic_fits(tmp_path / "data" / "raw" / "kepler" / "10797460" / "q1.fits", quarter=1)
    ok, meta = verify_fits_file(fits_path)
    assert ok is True
    assert meta["num_cadences"] == 100
    assert meta["quarter"] == 1
    assert abs(meta["time_coverage_days"] - 90.0) < 1e-6

    corrupt_path = tmp_path / "corrupt.fits"
    corrupt_path.write_bytes(b"NOT A FITS FILE")
    ok_bad, meta_bad = verify_fits_file(corrupt_path)
    assert ok_bad is False
    assert "error" in meta_bad

    manifest_path = tmp_path / "manifests" / "kepler_manifest.csv"
    manifest = DownloadManifest(manifest_path)
    key = build_manifest_key("Kepler", "10797460", "obs1", "q1.fits")
    fhash = compute_file_hash(fits_path)
    manifest.upsert(
        ManifestRecord(
            manifest_key=key,
            mission="Kepler",
            target_id="10797460",
            planet_ids="K00752.01,K00752.02",
            quarter=1,
            observation_id="obs1",
            product_filename="q1.fits",
            file_path="data/raw/kepler/10797460/q1.fits",
            file_hash=fhash,
            file_size_bytes=fits_path.stat().st_size,
            num_cadences=100,
            download_status="downloaded",
            attempt_count=1,
        )
    )
    manifest.save()

    reloaded = DownloadManifest(manifest_path)
    valid, reason = reloaded.is_existing_valid(key, project_root=tmp_path, verify_fits=True)
    assert valid is True
    assert reason == "valid"

    # Tamper with file to trigger hash_mismatch
    fits_path.write_bytes(b"tampered")
    valid_after, reason_after = reloaded.is_existing_valid(key, project_root=tmp_path, verify_fits=True)
    assert valid_after is False
    assert reason_after == "hash_mismatch"


def test_duplicate_detection_metadata_store_and_registry(tmp_path: Path) -> None:
    manifest = DownloadManifest(tmp_path / "kepler_manifest.csv")
    rec1 = ManifestRecord(
        manifest_key=build_manifest_key("Kepler", "1001", "obsA", "a.fits"),
        mission="Kepler",
        target_id="1001",
        observation_id="obsA",
        product_filename="a.fits",
        file_hash="abc123",
        download_status="downloaded",
    )
    rec2 = ManifestRecord(
        manifest_key=build_manifest_key("Kepler", "1001", "obsB", "b.fits"),
        mission="Kepler",
        target_id="1001",
        observation_id="obsB",
        product_filename="b.fits",
        file_hash="abc123",
        download_status="downloaded",
    )
    manifest.upsert(rec1)
    manifest.upsert(rec2)
    dups = manifest.detect_duplicates()
    assert len(dups) == 2

    store = MetadataStore(tmp_path / "metadata", mission="Kepler")
    store.upsert_target({"target_id": "1001", "target_status": "complete", "num_files_valid": 1})
    store.upsert_target({"target_id": "1002", "target_status": "failed", "num_files_failed": 1})
    store.save()

    reloaded_store = MetadataStore(tmp_path / "metadata", mission="Kepler")
    assert reloaded_store.get_failed_target_ids() == {"1002"}

    reg = DatasetRegistry(tmp_path / "dataset_registry.json")
    reg.register_run("run_1", "Kepler", "download", {"files_downloaded": 1}, input_path="test.csv")
    assert len(reg.runs) == 1
    assert reg.get_mission_state("Kepler")["last_run_id"] == "run_1"

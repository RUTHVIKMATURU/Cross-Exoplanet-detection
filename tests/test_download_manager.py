"""Offline tests for MAST search retries, raw FITS downloader, and incremental download manager."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from astropy.io import fits

from exoplanet_pipeline.acquisition.download_manager import DownloadManager
from exoplanet_pipeline.acquisition.lightcurve_downloader import LightcurveDownloader
from exoplanet_pipeline.acquisition.mast_client import (
    MastClient,
    SearchResultItem,
    retry_with_backoff,
)
from exoplanet_pipeline.config import load_config
from exoplanet_pipeline.storage.manifest import DownloadManifest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_project_copy(tmp_path: Path) -> Path:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for name in ("settings.yaml", "download.yaml", "preprocessing.yaml"):
        shutil.copy2(PROJECT_ROOT / "config" / name, cfg_dir / name)
    return tmp_path


def _create_fits(path: Path, quarter: int, seed_offset: float = 0.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    primary = fits.PrimaryHDU()
    primary.header["QUARTER"] = quarter
    t = np.linspace(130.0 + quarter * 90.0, 219.0 + quarter * 90.0, 60)
    f = np.ones(60, dtype=np.float32) + np.float32(seed_offset)
    hdu = fits.BinTableHDU.from_columns(
        [fits.Column(name="TIME", format="D", array=t), fits.Column(name="PDCSAP_FLUX", format="E", array=f)],
        name="LIGHTCURVE",
    )
    fits.HDUList([primary, hdu]).writeto(path, overwrite=True)
    return path


def test_retry_with_backoff_recovers_after_transient_error() -> None:
    attempts = {"count": 0}
    sleeps: list[float] = []

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise ConnectionError("Temporary MAST timeout")
        return "ok"

    result = retry_with_backoff(
        fn=flaky,
        max_retries=3,
        base_seconds=1.0,
        max_seconds=5.0,
        operation_name="flaky_op",
        sleep_fn=sleeps.append,
    )
    assert result == "ok"
    assert attempts["count"] == 3
    assert sleeps == [1.0, 2.0]


def test_incremental_download_skip_existing_retry_failed_and_dry_run(tmp_path: Path) -> None:
    proj = _make_project_copy(tmp_path)
    cfg = load_config(project_root=proj)
    cfg.ensure_directories()

    catalog1 = proj / "koi_batch1.csv"
    catalog1.write_text(
        "# header\n"
        "kepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_duration\n"
        "10797460,K00752.01,CONFIRMED,9.488,170.5,2.9\n"
        "10797460,K00752.02,CONFIRMED,54.418,162.5,4.5\n"
        "10848459,K00754.01,FALSE POSITIVE,1.737,170.3,2.4\n"
        "99999999,K09999.01,FALSE POSITIVE,5.0,150.0,2.0\n",
        encoding="utf-8",
    )

    fail_state = {"fail_10848459": True}
    download_calls: list[str] = []

    def fake_search(target: str, **kwargs) -> list[SearchResultItem]:
        tid = target.split()[-1]
        if tid == "99999999":
            return []  # No observations on MAST
        if tid == "10797460":
            return [
                SearchResultItem("Kepler", tid, target, 1, None, None, "Kepler", "long", 1800.0, "obs_107_q1", "kplr10797460_q1.fits"),
                SearchResultItem("Kepler", tid, target, 2, None, None, "Kepler", "long", 1800.0, "obs_107_q2", "kplr10797460_q2.fits"),
            ]
        return [
            SearchResultItem("Kepler", tid, target, 1, None, None, "Kepler", "long", 1800.0, "obs_108_q1", "kplr10848459_q1.fits"),
        ]

    def fake_download(item: SearchResultItem, staging_dir: Path) -> Path:
        download_calls.append(item.product_filename)
        if item.target_id == "10848459" and fail_state["fail_10848459"]:
            raise RuntimeError("Simulated MAST download failure")
        return _create_fits(staging_dir / item.product_filename, quarter=item.quarter or 1, seed_offset=float(item.target_id) * 1e-9)

    mast_client = MastClient(network_config=cfg.download.network, search_backend=fake_search, sleep_fn=lambda _: None)
    downloader = LightcurveDownloader(
        project_root=proj,
        raw_mission_dir=cfg.get_mission_raw_dir("Kepler"),
        network_config=cfg.download.network,
        storage_config=cfg.download.storage,
        download_backend=fake_download,
        sleep_fn=lambda _: None,
    )
    manager = DownloadManager(config=cfg, mast_client=mast_client, downloader=downloader)

    # 1. Dry run plans without downloading or creating manifest entries
    dry_summary = manager.run(mission="Kepler", input_path=catalog1, dry_run=True, show_progress=False)
    assert dry_summary.files_planned_dry_run == 3
    assert len(download_calls) == 0

    # 2. Initial download: 10797460 downloads 2 quarters, 10848459 fails, 99999999 has no observations
    summary1 = manager.run(mission="Kepler", input_path=catalog1, show_progress=False)
    assert summary1.unique_targets_requested == 3
    assert summary1.new_targets == 3
    assert summary1.files_downloaded == 2
    assert summary1.files_failed == 1
    assert summary1.targets_succeeded == 1
    assert summary1.targets_failed == 1
    assert summary1.targets_no_observations == 1

    raw_q1 = proj / "data" / "raw" / "kepler" / "10797460" / "kplr10797460_q1.fits"
    assert raw_q1.exists()
    original_bytes = raw_q1.read_bytes()

    # 3. Incremental update with retry_failed=True after transient outage clears
    download_calls.clear()
    fail_state["fail_10848459"] = False
    summary2 = manager.run(mission="Kepler", retry_failed=True, show_progress=False)
    assert summary2.files_downloaded == 1
    assert summary2.targets_succeeded == 1
    assert download_calls == ["kplr10848459_q1.fits"]

    # 4. Re-run full catalog: skips all 3 existing valid files without network downloads
    download_calls.clear()
    summary3 = manager.run(mission="Kepler", input_path=catalog1, show_progress=False)
    assert summary3.files_downloaded == 0
    assert summary3.files_skipped_existing == 3
    assert download_calls == []
    assert raw_q1.read_bytes() == original_bytes  # Raw FITS untouched

    # 5. Verify manifest records exist and contain multi-planet IDs on 10797460
    manifest_df = DownloadManifest(proj / "data" / "manifests" / "kepler_manifest.csv").to_dataframe()
    assert len(manifest_df) == 3
    row_107 = manifest_df[manifest_df["target_id"] == "10797460"].iloc[0]
    assert "K00752.01" in row_107["planet_ids"] and "K00752.02" in row_107["planet_ids"]


def test_adopts_valid_disk_fits_missing_from_manifest(tmp_path: Path) -> None:
    """If a valid FITS exists on disk from an interrupted run before manifest save, adopt it."""
    proj = _make_project_copy(tmp_path)
    cfg = load_config(project_root=proj)
    cfg.ensure_directories()

    catalog = proj / "koi_single.csv"
    catalog.write_text(
        "kepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_duration\n"
        "10797460,K00752.01,CONFIRMED,9.488,170.5,2.9\n",
        encoding="utf-8",
    )
    preexisting_fits = cfg.get_mission_raw_dir("Kepler") / "10797460" / "kplr10797460_q1.fits"
    _create_fits(preexisting_fits, quarter=1)

    download_calls: list[str] = []

    def fake_search(target: str, **kwargs) -> list[SearchResultItem]:
        return [
            SearchResultItem("Kepler", "10797460", target, 1, None, None, "Kepler", "long", 1800.0, "obs_q1", "kplr10797460_q1.fits"),
        ]

    def fake_download(item: SearchResultItem, staging_dir: Path) -> Path:
        download_calls.append(item.product_filename)
        raise AssertionError("Should adopt valid disk file instead of downloading")

    manager = DownloadManager(
        config=cfg,
        mast_client=MastClient(network_config=cfg.download.network, search_backend=fake_search, sleep_fn=lambda _: None),
        downloader=LightcurveDownloader(
            project_root=proj,
            raw_mission_dir=cfg.get_mission_raw_dir("Kepler"),
            network_config=cfg.download.network,
            storage_config=cfg.download.storage,
            download_backend=fake_download,
            sleep_fn=lambda _: None,
        ),
    )
    summary = manager.run(mission="Kepler", input_path=catalog, show_progress=False)
    assert summary.files_skipped_existing == 1
    assert summary.files_downloaded == 0
    assert download_calls == []
    assert len(DownloadManifest(proj / "data" / "manifests" / "kepler_manifest.csv").to_dataframe()) == 1


def test_parallel_workers_and_fast_skip_completed(tmp_path: Path) -> None:
    """Verify multi-worker download and fast-skip avoiding search calls on completed targets."""
    proj = _make_project_copy(tmp_path)
    cfg = load_config(project_root=proj)
    cfg.ensure_directories()

    catalog = proj / "koi_multi.csv"
    catalog.write_text(
        "kepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_duration\n"
        "10797460,K00752.01,CONFIRMED,9.488,170.5,2.9\n"
        "10848459,K00754.01,FALSE POSITIVE,1.737,170.3,2.4\n",
        encoding="utf-8",
    )
    search_calls: list[str] = []

    def fake_search(target: str, **kwargs) -> list[SearchResultItem]:
        search_calls.append(target)
        tid = target.split()[-1]
        return [
            SearchResultItem("Kepler", tid, target, q, None, None, "Kepler", "long", 1800.0, f"obs_{tid}_{q}", f"kplr{tid}_q{q}.fits")
            for q in (1, 2, 3)
        ]

    def fake_download(item: SearchResultItem, staging_dir: Path) -> Path:
        return _create_fits(staging_dir / item.product_filename, quarter=item.quarter or 1, seed_offset=float(item.target_id) * 1e-9 + (item.quarter or 0) * 1e-5)

    manager = DownloadManager(
        config=cfg,
        mast_client=MastClient(network_config=cfg.download.network, search_backend=fake_search, sleep_fn=lambda _: None),
        downloader=LightcurveDownloader(
            project_root=proj,
            raw_mission_dir=cfg.get_mission_raw_dir("Kepler"),
            network_config=cfg.download.network,
            storage_config=cfg.download.storage,
            download_backend=fake_download,
            sleep_fn=lambda _: None,
        ),
    )

    s1 = manager.run(mission="Kepler", input_path=catalog, show_progress=False, workers=4)
    assert s1.files_downloaded == 6
    assert s1.targets_succeeded == 2
    assert len(search_calls) == 2

    # Second run fast-skips completed targets without calling search_backend again
    search_calls.clear()
    s2 = manager.run(mission="Kepler", input_path=catalog, show_progress=False, workers=4, fast_skip_completed=True)
    assert s2.files_skipped_existing == 6
    assert s2.files_downloaded == 0
    assert search_calls == []

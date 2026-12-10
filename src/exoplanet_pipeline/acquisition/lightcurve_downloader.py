"""Raw FITS light-curve downloader preserving untouched original files."""

from __future__ import annotations

import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from exoplanet_pipeline.acquisition.mast_client import (
    SearchResultItem,
    configure_mast_timeout,
    retry_with_backoff,
)
from exoplanet_pipeline.config import NetworkConfig, StorageConfig
from exoplanet_pipeline.logging_config import get_logger
from exoplanet_pipeline.storage.manifest import (
    DownloadManifest,
    ManifestRecord,
    build_manifest_key,
    compute_file_hash,
    verify_fits_file,
)

logger = get_logger(__name__)


@dataclass
class DownloadOutcome:
    """Result of processing a single SearchResultItem."""

    record: ManifestRecord
    action: str  # "downloaded", "skipped_existing", "duplicate_skipped", "failed", "dry_run"
    verified: bool


def _default_download_backend(item: SearchResultItem, staging_dir: Path) -> Path:
    """Download a single Lightkurve SearchResult row to staging_dir and return FITS path."""
    if item.raw_item is None:
        raise ValueError(f"SearchResultItem '{item.product_filename}' has no downloadable raw_item")

    # Lightkurve's SearchResult.download returns LightCurve/Collection or path; local_path is on .filename/.meta
    lc_obj = item.raw_item.download(download_dir=str(staging_dir))
    fits_candidates = sorted(staging_dir.rglob("*.fits"))
    if item.product_filename:
        exact = [p for p in fits_candidates if p.name == item.product_filename]
        if exact:
            return exact[0]
    if fits_candidates:
        return fits_candidates[0]
    if lc_obj is not None and hasattr(lc_obj, "filename") and lc_obj.filename:
        candidate = Path(str(lc_obj.filename))
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Download finished but no FITS file found in {staging_dir}")


class LightcurveDownloader:
    """Downloads raw FITS products without altering them and records integrity metadata."""

    def __init__(
        self,
        project_root: Path,
        raw_mission_dir: Path,
        network_config: NetworkConfig,
        storage_config: StorageConfig,
        download_backend: Callable[[SearchResultItem, Path], Path] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.project_root = project_root
        self.raw_mission_dir = raw_mission_dir
        self.network_config = network_config
        self.storage_config = storage_config
        self._download_backend = download_backend or _default_download_backend
        self._sleep_fn = sleep_fn

    def _destination_path(self, item: SearchResultItem) -> Path:
        filename = item.product_filename or f"{item.mission.lower()}_{item.target_id}_{item.observation_id}.fits"
        if self.storage_config.download_dir_per_target:
            return self.raw_mission_dir / str(item.target_id) / filename
        return self.raw_mission_dir / filename

    def _relative_to_root(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.project_root)).replace("\\", "/")
        except ValueError:
            return str(path).replace("\\", "/")

    def download_item(
        self,
        item: SearchResultItem,
        planet_ids: str,
        manifest: DownloadManifest,
        force: bool = False,
        dry_run: bool = False,
    ) -> DownloadOutcome:
        """Download a single FITS product if missing/invalid or forced, without modifying raw FITS bytes."""
        key = build_manifest_key(
            mission=item.mission,
            target_id=item.target_id,
            observation_id=item.observation_id,
            product_filename=item.product_filename,
        )
        existing = manifest.get(key)
        prev_attempts = int(existing.get("attempt_count") or 0) if existing else 0
        dest_path = self._destination_path(item)

        if not force and self.storage_config.skip_existing_valid:
            is_valid, reason = manifest.is_existing_valid(
                manifest_key=key,
                project_root=self.project_root,
                verify_fits=self.storage_config.verify_fits,
                hash_algorithm=self.storage_config.hash_algorithm,
            )
            if is_valid:
                updated_rec = ManifestRecord(
                    **{
                        **existing,
                        "planet_ids": planet_ids,
                        "file_size_bytes": int(existing.get("file_size_bytes") or 0),
                        "num_cadences": int(existing.get("num_cadences") or 0),
                        "attempt_count": prev_attempts,
                        "quarter": item.quarter,
                        "campaign": item.campaign,
                        "sector": item.sector,
                        "time_start": float(existing["time_start"]) if existing.get("time_start") != "" else None,
                        "time_end": float(existing["time_end"]) if existing.get("time_end") != "" else None,
                        "time_coverage_days": (
                            float(existing["time_coverage_days"]) if existing.get("time_coverage_days") != "" else None
                        ),
                        "download_status": "skipped_existing",
                    }
                )
                return DownloadOutcome(record=updated_rec, action="skipped_existing", verified=True)

            # Never overwrite an existing raw file unless missing/corrupted or explicit force/overwrite_raw
            if dest_path.exists() and reason == "not_in_manifest":
                ok_disk, disk_meta = verify_fits_file(dest_path)
                if ok_disk:
                    file_hash = compute_file_hash(dest_path, self.storage_config.hash_algorithm)
                    rec = ManifestRecord(
                        manifest_key=key,
                        mission=item.mission,
                        target_id=item.target_id,
                        planet_ids=planet_ids,
                        quarter=item.quarter if item.quarter is not None else disk_meta.get("quarter"),
                        campaign=item.campaign if item.campaign is not None else disk_meta.get("campaign"),
                        sector=item.sector if item.sector is not None else disk_meta.get("sector"),
                        author=item.author,
                        cadence=item.cadence,
                        observation_id=item.observation_id,
                        product_filename=dest_path.name,
                        file_path=self._relative_to_root(dest_path),
                        file_hash=file_hash,
                        file_size_bytes=int(disk_meta["file_size_bytes"]),
                        download_timestamp=datetime.now(timezone.utc).isoformat(),
                        time_start=disk_meta.get("time_start"),
                        time_end=disk_meta.get("time_end"),
                        time_coverage_days=disk_meta.get("time_coverage_days"),
                        num_cadences=int(disk_meta.get("num_cadences", 0)),
                        download_status="skipped_existing",
                        error_message="",
                        attempt_count=prev_attempts,
                    )
                    return DownloadOutcome(record=rec, action="skipped_existing", verified=True)

        if dry_run:
            rec = ManifestRecord(
                manifest_key=key,
                mission=item.mission,
                target_id=item.target_id,
                planet_ids=planet_ids,
                quarter=item.quarter,
                campaign=item.campaign,
                sector=item.sector,
                author=item.author,
                cadence=item.cadence,
                observation_id=item.observation_id,
                product_filename=item.product_filename,
                file_path=self._relative_to_root(dest_path),
                download_status="pending",
                attempt_count=prev_attempts,
            )
            return DownloadOutcome(record=rec, action="dry_run", verified=False)

        if dest_path.exists() and not (force or self.storage_config.overwrite_raw):
            # Only replace if existing file failed verification (corrupted/empty)
            ok_existing, existing_meta = verify_fits_file(dest_path)
            if ok_existing:
                if self.storage_config.skip_existing_valid:
                    file_hash = compute_file_hash(dest_path, self.storage_config.hash_algorithm)
                    rec = ManifestRecord(
                        manifest_key=key,
                        mission=item.mission,
                        target_id=item.target_id,
                        planet_ids=planet_ids,
                        quarter=item.quarter if item.quarter is not None else existing_meta.get("quarter"),
                        campaign=item.campaign if item.campaign is not None else existing_meta.get("campaign"),
                        sector=item.sector if item.sector is not None else existing_meta.get("sector"),
                        author=item.author,
                        cadence=item.cadence,
                        observation_id=item.observation_id,
                        product_filename=dest_path.name,
                        file_path=self._relative_to_root(dest_path),
                        file_hash=file_hash,
                        file_size_bytes=int(existing_meta["file_size_bytes"]),
                        download_timestamp=datetime.now(timezone.utc).isoformat(),
                        time_start=existing_meta.get("time_start"),
                        time_end=existing_meta.get("time_end"),
                        time_coverage_days=existing_meta.get("time_coverage_days"),
                        num_cadences=int(existing_meta.get("num_cadences", 0)),
                        download_status="skipped_existing",
                        error_message="",
                        attempt_count=prev_attempts,
                    )
                    return DownloadOutcome(record=rec, action="skipped_existing", verified=True)
                raise PermissionError(
                    f"Refusing to overwrite existing valid raw FITS file without --force: {dest_path}"
                )

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        configure_mast_timeout(self.network_config.timeout_seconds)
        try:
            with tempfile.TemporaryDirectory(prefix="lk_stage_", dir=dest_path.parent) as tmp_dir_str:
                staging_dir = Path(tmp_dir_str)
                downloaded_path = retry_with_backoff(
                    fn=lambda: self._download_backend(item, staging_dir),
                    max_retries=self.network_config.max_retries,
                    base_seconds=self.network_config.backoff_base_seconds,
                    max_seconds=self.network_config.backoff_max_seconds,
                    operation_name=f"Download {item.product_filename}",
                    sleep_fn=self._sleep_fn,
                )
                downloaded_path = Path(downloaded_path)

                ok, fits_meta = verify_fits_file(downloaded_path)
                if not ok:
                    rec = ManifestRecord(
                        manifest_key=key,
                        mission=item.mission,
                        target_id=item.target_id,
                        planet_ids=planet_ids,
                        quarter=item.quarter,
                        campaign=item.campaign,
                        sector=item.sector,
                        author=item.author,
                        cadence=item.cadence,
                        observation_id=item.observation_id,
                        product_filename=item.product_filename,
                        download_timestamp=datetime.now(timezone.utc).isoformat(),
                        download_status="corrupted",
                        error_message=str(fits_meta.get("error", "FITS verification failed")),
                        attempt_count=prev_attempts + 1,
                    )
                    return DownloadOutcome(record=rec, action="failed", verified=False)

                file_hash = compute_file_hash(downloaded_path, self.storage_config.hash_algorithm)
                dup_key = manifest.has_hash(file_hash)
                if dup_key is not None and dup_key != key and not force:
                    existing_dup = manifest.get(dup_key) or {}
                    rec = ManifestRecord(
                        manifest_key=key,
                        mission=item.mission,
                        target_id=item.target_id,
                        planet_ids=planet_ids,
                        quarter=item.quarter if item.quarter is not None else fits_meta.get("quarter"),
                        campaign=item.campaign if item.campaign is not None else fits_meta.get("campaign"),
                        sector=item.sector if item.sector is not None else fits_meta.get("sector"),
                        author=item.author,
                        cadence=item.cadence,
                        observation_id=item.observation_id,
                        product_filename=item.product_filename,
                        file_path=str(existing_dup.get("file_path", "")),
                        file_hash=file_hash,
                        file_size_bytes=int(fits_meta["file_size_bytes"]),
                        download_timestamp=datetime.now(timezone.utc).isoformat(),
                        time_start=fits_meta.get("time_start"),
                        time_end=fits_meta.get("time_end"),
                        time_coverage_days=fits_meta.get("time_coverage_days"),
                        num_cadences=int(fits_meta.get("num_cadences", 0)),
                        download_status="duplicate_skipped",
                        error_message=f"Duplicate of {dup_key}",
                        attempt_count=prev_attempts + 1,
                    )
                    return DownloadOutcome(record=rec, action="duplicate_skipped", verified=True)

                # Copy untouched raw FITS bytes to final raw destination
                shutil.copy2(downloaded_path, dest_path)

            rec = ManifestRecord(
                manifest_key=key,
                mission=item.mission,
                target_id=item.target_id,
                planet_ids=planet_ids,
                quarter=item.quarter if item.quarter is not None else fits_meta.get("quarter"),
                campaign=item.campaign if item.campaign is not None else fits_meta.get("campaign"),
                sector=item.sector if item.sector is not None else fits_meta.get("sector"),
                author=item.author,
                cadence=item.cadence,
                observation_id=item.observation_id,
                product_filename=dest_path.name,
                file_path=self._relative_to_root(dest_path),
                file_hash=file_hash,
                file_size_bytes=int(fits_meta["file_size_bytes"]),
                download_timestamp=datetime.now(timezone.utc).isoformat(),
                time_start=fits_meta.get("time_start"),
                time_end=fits_meta.get("time_end"),
                time_coverage_days=fits_meta.get("time_coverage_days"),
                num_cadences=int(fits_meta.get("num_cadences", 0)),
                download_status="downloaded",
                error_message="",
                attempt_count=prev_attempts + 1,
            )
            return DownloadOutcome(record=rec, action="downloaded", verified=True)

        except Exception as exc:
            logger.error("Failed downloading %s (target=%s): %s", item.product_filename, item.target_id, exc)
            rec = ManifestRecord(
                manifest_key=key,
                mission=item.mission,
                target_id=item.target_id,
                planet_ids=planet_ids,
                quarter=item.quarter,
                campaign=item.campaign,
                sector=item.sector,
                author=item.author,
                cadence=item.cadence,
                observation_id=item.observation_id,
                product_filename=item.product_filename,
                download_timestamp=datetime.now(timezone.utc).isoformat(),
                download_status="failed",
                error_message=str(exc),
                attempt_count=prev_attempts + 1,
            )
            return DownloadOutcome(record=rec, action="failed", verified=False)

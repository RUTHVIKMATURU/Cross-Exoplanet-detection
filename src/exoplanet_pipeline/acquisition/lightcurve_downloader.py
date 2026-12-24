"""Raw FITS light-curve downloader preserving untouched original files."""

from __future__ import annotations

import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from exoplanet_pipeline.acquisition.mast_client import (
    SearchResultItem,
    configure_mast_timeout,
    get_http_session,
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


def _default_download_backend(
    item: SearchResultItem,
    staging_dir: Path,
    timeout_seconds: int = 60,
) -> Path:
    """Download a single product (direct STScI HTTP when available, else Lightkurve) into staging_dir."""
    if item.download_url:
        dest = staging_dir / (item.product_filename or f"{item.target_id}_{item.observation_id}.fits")
        resp = get_http_session().get(item.download_url, stream=True, timeout=max(10, int(timeout_seconds)))
        resp.raise_for_status()
        with dest.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=131072):
                if chunk:
                    handle.write(chunk)
        if not dest.exists() or dest.stat().st_size == 0:
            raise FileNotFoundError(f"Empty download from {item.download_url}")
        return dest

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
        self._has_custom_backend = download_backend is not None
        self._download_backend = download_backend or _default_download_backend
        self._sleep_fn = sleep_fn

    def _run_backend(self, item: SearchResultItem, staging_dir: Path) -> Path:
        if self._has_custom_backend:
            return self._download_backend(item, staging_dir)
        return _default_download_backend(
            item,
            staging_dir,
            timeout_seconds=self.network_config.timeout_seconds,
        )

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

    def _adopted_disk_outcome(
        self,
        key: str,
        item: SearchResultItem,
        planet_ids: str,
        dest_path: Path,
        disk_meta: dict[str, Any],
        prev_attempts: int,
    ) -> DownloadOutcome:
        """Build a skipped_existing outcome for an already-valid raw FITS file on disk."""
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

    def _preflight_item(
        self,
        item: SearchResultItem,
        planet_ids: str,
        manifest: DownloadManifest,
        force: bool,
        dry_run: bool,
    ) -> tuple[str, dict[str, Any] | None, int, Path, DownloadOutcome | None]:
        """Run manifest and disk checks on main thread before any network download."""
        key = build_manifest_key(
            mission=item.mission,
            target_id=item.target_id,
            observation_id=item.observation_id,
            product_filename=item.product_filename,
        )
        existing = manifest.get(key)
        if existing is None and item.product_filename:
            existing = manifest.find_by_target_filename(item.mission, item.target_id, item.product_filename)
            if existing is not None:
                key = str(existing["manifest_key"])

        prev_attempts = int(existing.get("attempt_count") or 0) if existing else 0
        dest_path = self._destination_path(item)

        if not force and self.storage_config.skip_existing_valid:
            is_valid, reason = manifest.is_existing_valid(
                manifest_key=key,
                project_root=self.project_root,
                verify_fits=self.storage_config.verify_fits,
                hash_algorithm=self.storage_config.hash_algorithm,
            )
            if is_valid and existing is not None:
                q_val = item.quarter if item.quarter is not None else (
                    int(existing["quarter"]) if str(existing.get("quarter", "")).isdigit() else None
                )
                c_val = item.campaign if item.campaign is not None else (
                    int(existing["campaign"]) if str(existing.get("campaign", "")).isdigit() else None
                )
                s_val = item.sector if item.sector is not None else (
                    int(existing["sector"]) if str(existing.get("sector", "")).isdigit() else None
                )
                updated_rec = ManifestRecord(
                    **{
                        **existing,
                        "planet_ids": planet_ids,
                        "file_size_bytes": int(existing.get("file_size_bytes") or 0),
                        "num_cadences": int(existing.get("num_cadences") or 0),
                        "attempt_count": prev_attempts,
                        "quarter": q_val,
                        "campaign": c_val,
                        "sector": s_val,
                        "time_start": float(existing["time_start"]) if existing.get("time_start") != "" else None,
                        "time_end": float(existing["time_end"]) if existing.get("time_end") != "" else None,
                        "time_coverage_days": (
                            float(existing["time_coverage_days"]) if existing.get("time_coverage_days") != "" else None
                        ),
                        "download_status": "skipped_existing",
                    }
                )
                return key, existing, prev_attempts, dest_path, DownloadOutcome(
                    record=updated_rec, action="skipped_existing", verified=True
                )

            if dest_path.exists() and reason == "not_in_manifest":
                ok_disk, disk_meta = verify_fits_file(dest_path)
                if ok_disk:
                    return key, existing, prev_attempts, dest_path, self._adopted_disk_outcome(
                        key, item, planet_ids, dest_path, disk_meta, prev_attempts
                    )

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
            return key, existing, prev_attempts, dest_path, DownloadOutcome(record=rec, action="dry_run", verified=False)

        if dest_path.exists() and not (force or self.storage_config.overwrite_raw):
            ok_existing, existing_meta = verify_fits_file(dest_path)
            if ok_existing:
                if self.storage_config.skip_existing_valid:
                    return key, existing, prev_attempts, dest_path, self._adopted_disk_outcome(
                        key, item, planet_ids, dest_path, existing_meta, prev_attempts
                    )
                raise PermissionError(
                    f"Refusing to overwrite existing valid raw FITS file without --force: {dest_path}"
                )

        return key, existing, prev_attempts, dest_path, None

    def _stage_and_verify_item(
        self,
        item: SearchResultItem,
        dest_path: Path,
    ) -> tuple[Path, Path, bool, dict[str, Any], str, Exception | None]:
        """Thread-safe network download into staging_dir, FITS verification, and SHA-256 computation."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(tempfile.mkdtemp(prefix="lk_stage_", dir=dest_path.parent))
        try:
            downloaded_path = retry_with_backoff(
                fn=lambda: self._run_backend(item, staging_dir),
                max_retries=self.network_config.max_retries,
                base_seconds=self.network_config.backoff_base_seconds,
                max_seconds=self.network_config.backoff_max_seconds,
                operation_name=f"Download {item.product_filename}",
                sleep_fn=self._sleep_fn,
            )
            downloaded_path = Path(downloaded_path)
            ok, fits_meta = verify_fits_file(downloaded_path)
            if not ok:
                return staging_dir, downloaded_path, False, fits_meta, "", None
            file_hash = compute_file_hash(downloaded_path, self.storage_config.hash_algorithm)
            return staging_dir, downloaded_path, True, fits_meta, file_hash, None
        except Exception as exc:
            return staging_dir, Path(), False, {}, "", exc

    def _finalize_staged_item(
        self,
        key: str,
        item: SearchResultItem,
        planet_ids: str,
        prev_attempts: int,
        dest_path: Path,
        manifest: DownloadManifest,
        force: bool,
        staged: tuple[Path, Path, bool, dict[str, Any], str, Exception | None],
    ) -> DownloadOutcome:
        """Finalize staged FITS on main thread (dedup check, copy to dest, cleanup temp dir)."""
        staging_dir, downloaded_path, ok, fits_meta, file_hash, exc = staged
        try:
            if exc is not None:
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
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    def download_items(
        self,
        items: list[SearchResultItem],
        planet_ids: str,
        manifest: DownloadManifest,
        force: bool = False,
        dry_run: bool = False,
        workers: int = 1,
    ) -> list[DownloadOutcome]:
        """Download multiple items, parallelizing network+verify across worker threads when workers > 1."""
        if not items:
            return []

        configure_mast_timeout(self.network_config.timeout_seconds)
        outcomes: list[DownloadOutcome | None] = [None] * len(items)
        pending: list[tuple[int, str, SearchResultItem, int, Path]] = []

        for idx, item in enumerate(items):
            try:
                key, _, prev_attempts, dest_path, quick = self._preflight_item(
                    item, planet_ids, manifest, force=force, dry_run=dry_run
                )
            except Exception as exc:
                key = build_manifest_key(item.mission, item.target_id, item.observation_id, item.product_filename)
                logger.error("Failed preflight for %s (target=%s): %s", item.product_filename, item.target_id, exc)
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
                    attempt_count=1,
                )
                outcomes[idx] = DownloadOutcome(record=rec, action="failed", verified=False)
                continue

            if quick is not None:
                outcomes[idx] = quick
            else:
                pending.append((idx, key, item, prev_attempts, dest_path))

        if pending:
            if workers > 1 and len(pending) > 1:
                with ThreadPoolExecutor(max_workers=min(workers, len(pending))) as pool:
                    staged_list = list(
                        pool.map(lambda entry: self._stage_and_verify_item(entry[2], entry[4]), pending)
                    )
            else:
                staged_list = [self._stage_and_verify_item(entry[2], entry[4]) for entry in pending]

            for (idx, key, item, prev_attempts, dest_path), staged in zip(pending, staged_list):
                outcomes[idx] = self._finalize_staged_item(
                    key=key,
                    item=item,
                    planet_ids=planet_ids,
                    prev_attempts=prev_attempts,
                    dest_path=dest_path,
                    manifest=manifest,
                    force=force,
                    staged=staged,
                )

        return [o for o in outcomes if o is not None]

    def download_item(
        self,
        item: SearchResultItem,
        planet_ids: str,
        manifest: DownloadManifest,
        force: bool = False,
        dry_run: bool = False,
    ) -> DownloadOutcome:
        """Download a single FITS product if missing/invalid or forced, without modifying raw FITS bytes."""
        return self.download_items(
            [item],
            planet_ids=planet_ids,
            manifest=manifest,
            force=force,
            dry_run=dry_run,
            workers=1,
        )[0]

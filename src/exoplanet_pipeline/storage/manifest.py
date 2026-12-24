"""Persistent download manifest, FITS integrity verification, and duplicate detection."""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from exoplanet_pipeline.logging_config import get_logger

logger = get_logger(__name__)

MANIFEST_COLUMNS: tuple[str, ...] = (
    "manifest_key",
    "mission",
    "target_id",
    "planet_ids",
    "quarter",
    "campaign",
    "sector",
    "author",
    "cadence",
    "observation_id",
    "product_filename",
    "file_path",
    "file_hash",
    "file_size_bytes",
    "download_timestamp",
    "time_start",
    "time_end",
    "time_coverage_days",
    "num_cadences",
    "download_status",
    "error_message",
    "attempt_count",
)


@dataclass
class ManifestRecord:
    """Single observation/product record in the persistent download manifest."""

    manifest_key: str
    mission: str
    target_id: str
    planet_ids: str = ""
    quarter: int | None = None
    campaign: int | None = None
    sector: int | None = None
    author: str = ""
    cadence: str = ""
    observation_id: str = ""
    product_filename: str = ""
    file_path: str = ""
    file_hash: str = ""
    file_size_bytes: int = 0
    download_timestamp: str = ""
    time_start: float | None = None
    time_end: float | None = None
    time_coverage_days: float | None = None
    num_cadences: int = 0
    download_status: str = "pending"
    error_message: str = ""
    attempt_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_manifest_key(
    mission: str,
    target_id: str,
    observation_id: str,
    product_filename: str,
) -> str:
    """Construct a deterministic unique key for an observation product."""
    obs = str(observation_id or "unknown_obs").strip()
    fname = str(product_filename or "unknown_file").strip()
    return f"{mission.lower()}:{str(target_id).strip()}:{obs}:{fname}"


def compute_file_hash(file_path: str | Path, algorithm: str = "sha256") -> str:
    """Compute cryptographic digest for a file in streaming chunks."""
    hasher = hashlib.new(algorithm)
    with Path(file_path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_fits_file(file_path: str | Path) -> tuple[bool, dict[str, Any]]:
    """Verify FITS readability without modifying the file, and extract light-curve metadata."""
    path = Path(file_path)
    if not path.exists() or not path.is_file() or path.stat().st_size == 0:
        return False, {"error": "File missing or empty"}

    try:
        from astropy.io import fits
    except ImportError as exc:  # pragma: no cover
        return False, {"error": f"astropy unavailable: {exc}"}

    try:
        with fits.open(path, memmap=False) as hdul:
            if len(hdul) == 0:
                return False, {"error": "FITS file has no HDUs"}

            primary_hdr = hdul[0].header
            quarter = primary_hdr.get("QUARTER")
            campaign = primary_hdr.get("CAMPAIGN")
            sector = primary_hdr.get("SECTOR")

            lc_hdu = None
            for hdu in hdul[1:]:
                if getattr(hdu, "data", None) is not None and hasattr(hdu.data, "names"):
                    names_upper = {n.upper() for n in (hdu.data.names or [])}
                    if "TIME" in names_upper:
                        lc_hdu = hdu
                        break

            if lc_hdu is None:
                return False, {"error": "No binary table HDU with TIME column found"}

            time_arr = np.asarray(lc_hdu.data["TIME"], dtype=float)
            num_cadences = int(len(time_arr))
            finite_time = time_arr[np.isfinite(time_arr)]
            if num_cadences == 0 or len(finite_time) == 0:
                return False, {"error": "Light curve contains zero finite TIME cadences"}

            t_start = float(np.min(finite_time))
            t_end = float(np.max(finite_time))
            return True, {
                "num_cadences": num_cadences,
                "time_start": t_start,
                "time_end": t_end,
                "time_coverage_days": float(t_end - t_start),
                "quarter": int(quarter) if quarter is not None and str(quarter).isdigit() else None,
                "campaign": int(campaign) if campaign is not None and str(campaign).isdigit() else None,
                "sector": int(sector) if sector is not None and str(sector).isdigit() else None,
                "file_size_bytes": int(path.stat().st_size),
            }
    except Exception as exc:
        return False, {"error": f"FITS verification failed: {exc}"}


def atomic_write_csv(df: pd.DataFrame, destination: Path) -> None:
    """Write a DataFrame to CSV atomically using a temporary file in the same directory."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{destination.stem}_", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, destination)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class DownloadManifest:
    """Persistent manifest tracking all raw observation downloads and integrity hashes."""

    def __init__(self, manifest_path: str | Path) -> None:
        self.manifest_path = Path(manifest_path)
        self._records: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if not self.manifest_path.exists():
            self._records = {}
            return
        df = pd.read_csv(self.manifest_path, dtype=str, keep_default_na=False)
        self._records = {}
        for row in df.to_dict(orient="records"):
            key = str(row.get("manifest_key", "")).strip()
            if key:
                self._records[key] = row

    def save(self) -> None:
        if not self._records:
            df = pd.DataFrame(columns=list(MANIFEST_COLUMNS))
        else:
            df = pd.DataFrame(list(self._records.values()))
            for col in MANIFEST_COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            df = df[list(MANIFEST_COLUMNS)].sort_values(["mission", "target_id", "product_filename", "manifest_key"])
        atomic_write_csv(df, self.manifest_path)

    def to_dataframe(self) -> pd.DataFrame:
        if not self._records:
            return pd.DataFrame(columns=list(MANIFEST_COLUMNS))
        df = pd.DataFrame(list(self._records.values()))
        for col in MANIFEST_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[list(MANIFEST_COLUMNS)].reset_index(drop=True)

    def upsert(self, record: ManifestRecord | dict[str, Any]) -> None:
        data = record.to_dict() if isinstance(record, ManifestRecord) else dict(record)
        key = str(data["manifest_key"])
        normalized: dict[str, Any] = {}
        for col in MANIFEST_COLUMNS:
            val = data.get(col)
            normalized[col] = "" if val is None else val
        self._records[key] = normalized

    def get(self, manifest_key: str) -> dict[str, Any] | None:
        return self._records.get(manifest_key)

    def get_records_for_target(self, target_id: str) -> list[dict[str, Any]]:
        """Return all manifest records belonging to a target_id."""
        tid = str(target_id).strip()
        return [r for r in self._records.values() if str(r.get("target_id", "")).strip() == tid]

    def find_by_target_filename(self, mission: str, target_id: str, product_filename: str) -> dict[str, Any] | None:
        """Find an existing manifest record by (mission, target_id, product_filename)."""
        m_low = mission.strip().lower()
        tid = str(target_id).strip()
        fname = str(product_filename).strip()
        for rec in self._records.values():
            if (
                str(rec.get("mission", "")).strip().lower() == m_low
                and str(rec.get("target_id", "")).strip() == tid
                and str(rec.get("product_filename", "")).strip() == fname
            ):
                return rec
        return None

    def get_known_target_ids(self) -> set[str]:
        return {
            str(r["target_id"])
            for r in self._records.values()
            if str(r.get("target_id", "")).strip()
        }

    def get_failed_target_ids(self) -> set[str]:
        return {
            str(r["target_id"])
            for r in self._records.values()
            if str(r.get("download_status", "")).lower() in {"failed", "corrupted"}
            and str(r.get("target_id", "")).strip()
        }

    def has_hash(self, file_hash: str) -> str | None:
        """Return existing manifest_key if a valid downloaded record already has this file hash."""
        if not file_hash:
            return None
        for key, rec in self._records.items():
            if rec.get("file_hash") == file_hash and rec.get("download_status") in {"downloaded", "skipped_existing"}:
                return key
        return None

    def is_existing_valid(
        self,
        manifest_key: str,
        project_root: Path,
        verify_fits: bool = True,
        hash_algorithm: str = "sha256",
    ) -> tuple[bool, str]:
        """Check whether an observation in the manifest exists on disk and passes hash/FITS checks."""
        rec = self._records.get(manifest_key)
        if rec is None:
            return False, "not_in_manifest"
        if rec.get("download_status") not in {"downloaded", "skipped_existing"}:
            return False, f"status_{rec.get('download_status', 'unknown')}"

        rel_or_abs = str(rec.get("file_path", "")).strip()
        if not rel_or_abs:
            return False, "missing_file_path"
        path = Path(rel_or_abs)
        if not path.is_absolute():
            path = project_root / path
        if not path.exists() or path.stat().st_size == 0:
            return False, "file_missing_on_disk"

        expected_hash = str(rec.get("file_hash", "")).strip()
        if expected_hash:
            actual_hash = compute_file_hash(path, algorithm=hash_algorithm)
            if actual_hash != expected_hash:
                return False, "hash_mismatch"

        if verify_fits:
            ok, meta = verify_fits_file(path)
            if not ok:
                return False, f"corrupted_fits:{meta.get('error', '')}"

        return True, "valid"

    def detect_duplicates(self) -> pd.DataFrame:
        """Identify duplicate file hashes or duplicate observation/product pairs in the manifest."""
        df = self.to_dataframe()
        if df.empty:
            return df

        valid_df = df[df["file_hash"].astype(str).str.len() > 0].copy()
        if valid_df.empty:
            return valid_df

        dup_hash = valid_df[valid_df.duplicated(subset=["file_hash"], keep=False)]
        dup_obs = valid_df[
            (valid_df["observation_id"].astype(str).str.len() > 0)
            & valid_df.duplicated(subset=["mission", "observation_id", "product_filename"], keep=False)
        ]
        combined = pd.concat([dup_hash, dup_obs], axis=0).drop_duplicates(subset=["manifest_key"])
        return combined.reset_index(drop=True)

    def summarize(self) -> dict[str, Any]:
        df = self.to_dataframe()
        if df.empty:
            return {
                "total_manifest_records": 0,
                "unique_targets": 0,
                "status_counts": {},
                "duplicate_records": 0,
            }
        status_counts = {str(k): int(v) for k, v in df["download_status"].value_counts().items()}
        return {
            "total_manifest_records": int(len(df)),
            "unique_targets": int(df["target_id"].replace("", pd.NA).dropna().nunique()),
            "status_counts": status_counts,
            "duplicate_records": int(len(self.detect_duplicates())),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }

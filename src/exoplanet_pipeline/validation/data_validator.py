"""Dataset, FITS integrity, and preprocessed light-curve validation checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from exoplanet_pipeline.config import PipelineConfig
from exoplanet_pipeline.logging_config import get_logger
from exoplanet_pipeline.storage.manifest import DownloadManifest

logger = get_logger(__name__)


@dataclass(frozen=True)
class ValidationIssue:
    """Single validation warning or error discovered during dataset audit."""

    severity: str  # "error" or "warning"
    code: str
    message: str
    target_id: str = ""
    file_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationResult:
    """Result returned by DataValidator."""

    passed: bool
    issues: list[ValidationIssue]
    metrics: dict[str, Any]

    @property
    def issues_df(self) -> pd.DataFrame:
        if not self.issues:
            return pd.DataFrame(columns=["severity", "code", "message", "target_id", "file_path"])
        return pd.DataFrame([issue.to_dict() for issue in self.issues])


class DataValidator:
    """Validates raw manifest integrity, duplicates, and processed light-curve outputs."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def validate_manifest(
        self,
        manifest: DownloadManifest,
        verify_fits: bool = False,
    ) -> tuple[list[ValidationIssue], dict[str, Any]]:
        issues: list[ValidationIssue] = []
        df = manifest.to_dataframe()
        if df.empty:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="empty_manifest",
                    message="Download manifest contains zero observation records.",
                )
            )
            return issues, {"manifest_records": 0, "valid_files": 0, "invalid_files": 0, "duplicate_records": 0}

        valid_files = 0
        invalid_files = 0
        for row in df.to_dict(orient="records"):
            status = str(row.get("download_status", ""))
            tid = str(row.get("target_id", ""))
            fpath = str(row.get("file_path", ""))
            key = str(row.get("manifest_key", ""))

            if status in {"failed", "corrupted"}:
                invalid_files += 1
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code=f"download_{status}",
                        message=str(row.get("error_message") or f"Observation status is {status}"),
                        target_id=tid,
                        file_path=fpath,
                    )
                )
                continue

            if status in {"downloaded", "skipped_existing"}:
                ok, reason = manifest.is_existing_valid(
                    manifest_key=key,
                    project_root=self.config.project_root,
                    verify_fits=verify_fits,
                    hash_algorithm=self.config.download.storage.hash_algorithm,
                )
                if ok:
                    valid_files += 1
                else:
                    invalid_files += 1
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="invalid_raw_file",
                            message=f"Raw file failed integrity check: {reason}",
                            target_id=tid,
                            file_path=fpath,
                        )
                    )

        dups_df = manifest.detect_duplicates()
        if not dups_df.empty:
            for row in dups_df.to_dict(orient="records"):
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="duplicate_observation",
                        message="Duplicate file hash or observation/product identifier detected.",
                        target_id=str(row.get("target_id", "")),
                        file_path=str(row.get("file_path", "")),
                    )
                )

        metrics = {
            "manifest_records": int(len(df)),
            "valid_files": int(valid_files),
            "invalid_files": int(invalid_files),
            "duplicate_records": int(len(dups_df)),
        }
        return issues, metrics

    def validate_processed_run(
        self,
        processing_run_dir: str | Path,
    ) -> tuple[list[ValidationIssue], dict[str, Any], pd.DataFrame]:
        """Validate processed .npz light curves and provenance in a preprocessing run directory."""
        run_dir = Path(processing_run_dir)
        index_path = run_dir / "processing_index.csv"
        issues: list[ValidationIssue] = []

        if not index_path.exists():
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="missing_processing_index",
                    message=f"No processing_index.csv found in {run_dir}",
                )
            )
            return issues, {"processed_products": 0, "processed_valid": 0, "processed_failed": 0}, pd.DataFrame()

        index_df = pd.read_csv(index_path)
        valid_count = 0
        failed_count = 0
        lengths: list[int] = []
        missing_pcts: list[float] = []

        for row in index_df.to_dict(orient="records"):
            tid = str(row.get("target_id", ""))
            npz_rel = str(row.get("processed_npz_path", "") or "")
            if str(row.get("status", "")) != "success":
                failed_count += 1
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="preprocessing_failed",
                        message=str(row.get("error_message") or "Preprocessing failed"),
                        target_id=tid,
                        file_path=str(row.get("source_fits_path", "")),
                    )
                )
                continue

            npz_path = Path(npz_rel)
            if not npz_path.is_absolute():
                npz_path = self.config.project_root / npz_path
            if not npz_path.exists():
                failed_count += 1
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="missing_processed_npz",
                        message="Processed .npz file missing on disk.",
                        target_id=tid,
                        file_path=npz_rel,
                    )
                )
                continue

            with np.load(npz_path) as arrs:
                has_raw = "raw_time" in arrs and "raw_flux" in arrs
                if not has_raw:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="missing_raw_arrays",
                            message="Processed product does not preserve raw_time/raw_flux arrays.",
                            target_id=tid,
                            file_path=npz_rel,
                        )
                    )
                    failed_count += 1
                    continue

                flux = arrs["flux"]
                time_arr = arrs["time"]
                if len(flux) == 0 or not np.all(np.isfinite(flux)) or not np.all(np.isfinite(time_arr)):
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="nonfinite_processed_array",
                            message="Processed light curve is empty or contains non-finite values.",
                            target_id=tid,
                            file_path=npz_rel,
                        )
                    )
                    failed_count += 1
                    continue

                valid_count += 1
                lengths.append(int(len(flux)))
                raw_len = int(len(arrs["raw_flux"]))
                removed_missing = int(row.get("removed_missing_cadences") or 0)
                if raw_len > 0:
                    missing_pcts.append(100.0 * removed_missing / raw_len)

        metrics = {
            "processed_products": int(len(index_df)),
            "processed_valid": int(valid_count),
            "processed_failed": int(failed_count),
            "mean_missing_data_pct": float(np.mean(missing_pcts)) if missing_pcts else 0.0,
            "processed_lengths": lengths,
        }
        return issues, metrics, index_df

    def validate(
        self,
        manifest: DownloadManifest,
        processing_run_dir: str | Path | None = None,
        verify_fits: bool = False,
    ) -> ValidationResult:
        """Run raw manifest validation and optional processed-run validation."""
        issues, manifest_metrics = self.validate_manifest(manifest, verify_fits=verify_fits)
        combined_metrics: dict[str, Any] = dict(manifest_metrics)

        if processing_run_dir is not None:
            proc_issues, proc_metrics, _ = self.validate_processed_run(processing_run_dir)
            issues.extend(proc_issues)
            combined_metrics.update(proc_metrics)

        has_errors = any(i.severity == "error" for i in issues)
        return ValidationResult(passed=not has_errors, issues=issues, metrics=combined_metrics)

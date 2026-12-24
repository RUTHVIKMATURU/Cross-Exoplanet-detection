"""Persistent target-level and planet-level metadata store."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from exoplanet_pipeline.storage.manifest import atomic_write_csv

TARGET_METADATA_COLUMNS: tuple[str, ...] = (
    "mission",
    "target_id",
    "target_name",
    "planet_ids",
    "num_planet_records",
    "dispositions",
    "has_mixed_labels",
    "target_status",
    "num_observations_found",
    "num_files_valid",
    "num_files_failed",
    "quarters_or_sectors",
    "last_error",
    "last_updated_utc",
)


class MetadataStore:
    """Maintains target-level acquisition state and links multi-planet records to host stars."""

    def __init__(self, metadata_dir: str | Path, mission: str) -> None:
        self.metadata_dir = Path(metadata_dir)
        self.mission = mission
        self.targets_path = self.metadata_dir / f"{mission.lower()}_targets_metadata.csv"
        self._targets: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if not self.targets_path.exists():
            self._targets = {}
            return
        df = pd.read_csv(self.targets_path, dtype=str, keep_default_na=False)
        self._targets = {
            str(row["target_id"]): row
            for row in df.to_dict(orient="records")
            if str(row.get("target_id", "")).strip()
        }

    def save(self) -> None:
        if not self._targets:
            df = pd.DataFrame(columns=list(TARGET_METADATA_COLUMNS))
        else:
            df = pd.DataFrame(list(self._targets.values()))
            for col in TARGET_METADATA_COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            df = df[list(TARGET_METADATA_COLUMNS)].sort_values("target_id")
        atomic_write_csv(df, self.targets_path)

    def upsert_target(self, target_info: dict[str, Any]) -> None:
        tid = str(target_info["target_id"])
        row = {col: "" for col in TARGET_METADATA_COLUMNS}
        row.update(target_info)
        row["mission"] = self.mission
        row["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
        self._targets[tid] = row

    def get_target(self, target_id: str) -> dict[str, Any] | None:
        return self._targets.get(str(target_id).strip())

    def get_known_target_ids(self) -> set[str]:
        return set(self._targets.keys())

    def get_failed_target_ids(self) -> set[str]:
        return {
            tid
            for tid, rec in self._targets.items()
            if str(rec.get("target_status", "")).lower() in {"failed", "partial_failure", "no_observations"}
        }

    def to_dataframe(self) -> pd.DataFrame:
        if not self._targets:
            return pd.DataFrame(columns=list(TARGET_METADATA_COLUMNS))
        df = pd.DataFrame(list(self._targets.values()))
        for col in TARGET_METADATA_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[list(TARGET_METADATA_COLUMNS)].reset_index(drop=True)

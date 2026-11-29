"""Persistent dataset registry tracking ingestion and acquisition runs."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class DatasetRegistry:
    """Append-only JSON registry recording dataset versions, input catalogs, and run summaries."""

    def __init__(self, registry_path: str | Path) -> None:
        self.registry_path = Path(registry_path)
        self._data: dict[str, Any] = {"datasets": {}, "runs": []}
        self.load()

    def load(self) -> None:
        if not self.registry_path.exists():
            self._data = {"datasets": {}, "runs": []}
            return
        with self.registry_path.open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            self._data = {
                "datasets": loaded.get("datasets", {}),
                "runs": loaded.get("runs", []),
            }

    def save(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.registry_path.stem}_",
            suffix=".tmp",
            dir=self.registry_path.parent,
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with tmp_path.open("w", encoding="utf-8") as handle:
                json.dump(self._data, handle, indent=2)
            os.replace(tmp_path, self.registry_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def register_run(
        self,
        run_id: str,
        mission: str,
        action: str,
        summary: dict[str, Any],
        input_path: str | None = None,
    ) -> None:
        entry = {
            "run_id": run_id,
            "mission": mission,
            "action": action,
            "input_path": input_path,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
        }
        self._data["runs"].append(entry)
        self._data["datasets"][mission.lower()] = {
            "last_run_id": run_id,
            "last_action": action,
            "last_input_path": input_path or self._data["datasets"].get(mission.lower(), {}).get("last_input_path"),
            "last_updated_utc": entry["timestamp_utc"],
            "latest_summary": summary,
        }
        self.save()

    def get_mission_state(self, mission: str) -> dict[str, Any] | None:
        return self._data["datasets"].get(mission.lower())

    @property
    def runs(self) -> list[dict[str, Any]]:
        return list(self._data["runs"])

"""Target identifier validation and authoritative catalogue resolution.

Ensures Planet ID, KOI ID, KIC ID, and TIC ID are never conflated, and resolves
missing KIC/TIC identifiers via NASA Exoplanet Archive or a local lookup table.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import pandas as pd

from exoplanet_pipeline.logging_config import get_logger

logger = get_logger(__name__)

_NUMERIC_ID_RE = re.compile(r"^\s*(?:kic|tic)?[\s:_-]*(\d+)(?:\.0+)?\s*$", re.IGNORECASE)
_KOI_PATTERN_RE = re.compile(r"^K\d{5}\.\d{2}$", re.IGNORECASE)


@dataclass(frozen=True)
class TargetResolution:
    """Result of validating or resolving a single target identifier."""

    target_id: str | None
    canonical_target_name: str | None
    id_type: str  # "KIC" or "TIC"
    mapping_status: str  # "direct", "resolved_archive", "resolved_local", "unresolved", "invalid_identifier"
    mapping_source: str
    notes: str = ""


class TargetResolver(Protocol):
    """Protocol for resolving missing KIC/TIC target IDs from external/local catalogues."""

    def resolve(
        self,
        mission: str,
        koi_id: str | None = None,
        toi_id: str | None = None,
        planet_id: str | None = None,
        kepler_name: str | None = None,
    ) -> TargetResolution | None:
        ...


def parse_star_id(raw_value: object, expected_prefix: str) -> tuple[str | None, str]:
    """Validate and extract a purely numeric KIC or TIC ID.

    Rejects KOI names (e.g., K00752.01), planet names (e.g., Kepler-227 b),
    and arbitrary strings so they are never treated as a KIC/TIC ID.
    """
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return None, "missing"

    text = str(raw_value).strip()
    if not text or text.lower() in {"nan", "none", "null", "na"}:
        return None, "missing"

    if _KOI_PATTERN_RE.match(text):
        return None, f"rejected_koi_like_value:{text}"

    # Reject explicit wrong-mission prefix (e.g., TIC given when KIC expected)
    lowered = text.lower()
    if expected_prefix == "KIC" and lowered.startswith("tic"):
        return None, f"wrong_mission_prefix:{text}"
    if expected_prefix == "TIC" and lowered.startswith("kic"):
        return None, f"wrong_mission_prefix:{text}"

    match = _NUMERIC_ID_RE.match(text)
    if not match:
        return None, f"non_numeric_identifier:{text}"

    numeric_id = str(int(match.group(1)))
    if int(numeric_id) <= 0:
        return None, f"non_positive_identifier:{text}"
    return numeric_id, "ok"


class LocalCatalogResolver:
    """Offline dictionary-backed resolver for unit tests and local cross-match tables."""

    def __init__(self, lookup: dict[str, str], source_name: str = "local_catalog") -> None:
        self._lookup = {str(k).strip().upper(): str(v).strip() for k, v in lookup.items()}
        self._source_name = source_name

    def resolve(
        self,
        mission: str,
        koi_id: str | None = None,
        toi_id: str | None = None,
        planet_id: str | None = None,
        kepler_name: str | None = None,
    ) -> TargetResolution | None:
        id_type = "KIC" if mission.lower() == "kepler" else "TIC"
        for candidate in (koi_id, toi_id, kepler_name, planet_id):
            if candidate is None or pd.isna(candidate):
                continue
            key = str(candidate).strip().upper()
            if key in self._lookup:
                parsed, status = parse_star_id(self._lookup[key], id_type)
                if parsed is not None:
                    return TargetResolution(
                        target_id=parsed,
                        canonical_target_name=f"{id_type} {parsed}",
                        id_type=id_type,
                        mapping_status="resolved_local",
                        mapping_source=self._source_name,
                        notes=f"Resolved from key '{candidate}'",
                    )
        return None


class NasaExoplanetArchiveResolver:
    """Resolves missing KIC/TIC IDs via astroquery NASA Exoplanet Archive TAP service."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], TargetResolution | None] = {}

    def resolve(
        self,
        mission: str,
        koi_id: str | None = None,
        toi_id: str | None = None,
        planet_id: str | None = None,
        kepler_name: str | None = None,
    ) -> TargetResolution | None:
        mission_norm = mission.lower()
        id_type = "KIC" if mission_norm == "kepler" else "TIC"

        queries: list[tuple[str, str, str]] = []
        if mission_norm == "kepler":
            if koi_id and not pd.isna(koi_id):
                queries.append(("koi", "kepoi_name", str(koi_id).strip()))
            if kepler_name and not pd.isna(kepler_name):
                queries.append(("koi", "kepler_name", str(kepler_name).strip()))
            if planet_id and not pd.isna(planet_id):
                queries.append(("ps", "pl_name", str(planet_id).strip()))
        elif mission_norm == "tess":
            if toi_id and not pd.isna(toi_id):
                queries.append(("toi", "toi", str(toi_id).strip()))
            if planet_id and not pd.isna(planet_id):
                queries.append(("ps", "pl_name", str(planet_id).strip()))

        for table, col, val in queries:
            cache_key = (f"{table}:{col}", val)
            if cache_key in self._cache:
                cached = self._cache[cache_key]
                if cached is not None:
                    return cached
                continue

            resolution = self._query_archive(table=table, column=col, value=val, id_type=id_type)
            self._cache[cache_key] = resolution
            if resolution is not None:
                return resolution
        return None

    def _query_archive(
        self,
        table: str,
        column: str,
        value: str,
        id_type: str,
    ) -> TargetResolution | None:
        try:
            from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive
        except ImportError as exc:
            logger.warning("astroquery is unavailable for archive target lookup: %s", exc)
            return None

        safe_value = value.replace("'", "''")
        try:
            if table == "koi":
                result = NasaExoplanetArchive.query_criteria(
                    table="cumulative",
                    select="kepid,kepoi_name,kepler_name",
                    where=f"{column}='{safe_value}'",
                )
                target_col = "kepid"
            elif table == "toi":
                result = NasaExoplanetArchive.query_criteria(
                    table="toi",
                    select="tid,toi",
                    where=f"{column}={safe_value}" if safe_value.replace(".", "", 1).isdigit() else f"{column}='{safe_value}'",
                )
                target_col = "tid"
            else:
                result = NasaExoplanetArchive.query_criteria(
                    table="ps",
                    select="pl_name,tic_id",
                    where=f"{column}='{safe_value}'",
                )
                target_col = "tic_id"
        except Exception as exc:  # pragma: no cover - network dependent
            logger.warning("NASA Exoplanet Archive lookup failed for %s=%s: %s", column, value, exc)
            return None

        if len(result) == 0:
            return None

        raw_id = result[target_col][0]
        parsed, status = parse_star_id(raw_id, id_type)
        if parsed is None:
            return None

        return TargetResolution(
            target_id=parsed,
            canonical_target_name=f"{id_type} {parsed}",
            id_type=id_type,
            mapping_status="resolved_archive",
            mapping_source=f"nasa_exoplanet_archive:{table}",
            notes=f"Resolved via {column}={value} ({status})",
        )


def resolve_targets(
    df: pd.DataFrame,
    mission: str = "Kepler",
    resolver: TargetResolver | None = None,
    use_archive_fallback: bool = False,
) -> pd.DataFrame:
    """Validate and resolve authoritative star IDs (KIC for Kepler, TIC for TESS) per row.

    Does not drop unresolved rows; records mapping_status and mapping_source on every row.
    """
    mission_norm = mission.strip().lower()
    if mission_norm not in {"kepler", "tess"}:
        raise ValueError(f"Unsupported mission '{mission}'. Expected 'Kepler' or 'TESS'.")

    id_type = "KIC" if mission_norm == "kepler" else "TIC"
    primary_col = "kic_id" if mission_norm == "kepler" else "tic_id"

    effective_resolver = resolver
    if effective_resolver is None and use_archive_fallback:
        effective_resolver = NasaExoplanetArchiveResolver()

    out = df.copy()
    target_ids: list[str | None] = []
    target_names: list[str | None] = []
    statuses: list[str] = []
    sources: list[str] = []
    notes_list: list[str] = []

    for idx, row in out.iterrows():
        raw_star_val = row.get(primary_col)
        parsed, reason = parse_star_id(raw_star_val, id_type)

        if parsed is not None:
            target_ids.append(parsed)
            target_names.append(f"{id_type} {parsed}")
            statuses.append("direct")
            sources.append(f"input_column:{primary_col}")
            notes_list.append("")
            continue

        # Attempt authoritative lookup when direct KIC/TIC ID is missing or invalid
        resolution: TargetResolution | None = None
        if effective_resolver is not None:
            resolution = effective_resolver.resolve(
                mission=mission,
                koi_id=row.get("koi_id"),
                toi_id=row.get("toi_id"),
                planet_id=row.get("planet_id"),
                kepler_name=row.get("kepler_name"),
            )

        if resolution is not None and resolution.target_id is not None:
            target_ids.append(resolution.target_id)
            target_names.append(resolution.canonical_target_name)
            statuses.append(resolution.mapping_status)
            sources.append(resolution.mapping_source)
            notes_list.append(resolution.notes)
        else:
            target_ids.append(None)
            target_names.append(None)
            is_invalid = reason != "missing"
            statuses.append("invalid_identifier" if is_invalid else "unresolved")
            sources.append("none")
            notes_list.append(reason if is_invalid else "No valid target ID and lookup returned no match")

    out["target_id"] = target_ids
    out["target_name"] = target_names
    out["target_id_type"] = id_type
    out["mapping_status"] = statuses
    out["mapping_source"] = sources
    out["mapping_notes"] = notes_list

    # Keep canonical kic_id / tic_id synchronized with resolved numeric string when applicable
    if mission_norm == "kepler":
        out["kic_id"] = out["target_id"]
    else:
        out["tic_id"] = out["target_id"]

    resolved_count = int(out["target_id"].notna().sum())
    unresolved_count = int(len(out) - resolved_count)
    logger.info(
        "Target resolution complete for mission=%s: total=%d, resolved=%d, unresolved=%d",
        mission,
        len(out),
        resolved_count,
        unresolved_count,
    )
    return out

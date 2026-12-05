"""NASA MAST search client using Lightkurve with retry/backoff and deduplication."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from exoplanet_pipeline.config import MissionDownloadConfig, NetworkConfig
from exoplanet_pipeline.logging_config import get_logger

logger = get_logger(__name__)

_QUARTER_RE = re.compile(r"Quarter\s+(\d+)", re.IGNORECASE)
_CAMPAIGN_RE = re.compile(r"Campaign\s+(\d+)", re.IGNORECASE)
_SECTOR_RE = re.compile(r"Sector\s+(\d+)", re.IGNORECASE)


@dataclass
class SearchResultItem:
    """Normalized metadata for a single Lightkurve/MAST observation product."""

    mission: str
    target_id: str
    target_name: str
    quarter: int | None
    campaign: int | None
    sector: int | None
    author: str
    cadence: str
    exptime: float | None
    observation_id: str
    product_filename: str
    raw_item: Any = None


def retry_with_backoff(
    fn: Callable[[], Any],
    max_retries: int,
    base_seconds: float,
    max_seconds: float,
    operation_name: str,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Execute fn with exponential backoff retries on transient exceptions."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            delay = min(base_seconds * (2**attempt), max_seconds)
            logger.warning(
                "%s failed (attempt %d/%d): %s. Retrying in %.2fs...",
                operation_name,
                attempt + 1,
                max_retries + 1,
                exc,
                delay,
            )
            sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


def _parse_int_match(pattern: re.Pattern[str], text: str) -> int | None:
    match = pattern.search(text)
    return int(match.group(1)) if match else None


def _safe_str(val: Any) -> str:
    if val is None:
        return ""
    text = str(val).strip()
    return "" if text.lower() in {"nan", "none", "--"} else text


def _safe_float(val: Any) -> float | None:
    try:
        if val is None:
            return None
        if hasattr(val, "value"):
            val = val.value
        return float(val)
    except (TypeError, ValueError):
        return None


def configure_mast_timeout(timeout_seconds: int | float) -> None:
    """Apply configured network timeout to astroquery.mast so hung requests fail and retry."""
    try:
        import astroquery.mast as mast_mod

        mast_mod.conf.timeout = int(timeout_seconds)
        if hasattr(mast_mod, "Observations"):
            mast_mod.Observations.TIMEOUT = int(timeout_seconds)
    except Exception:
        pass


def _default_lightkurve_search(**kwargs: Any) -> Any:
    import lightkurve as lk

    return lk.search_lightcurve(**kwargs)


class MastClient:
    """Queries NASA MAST via Lightkurve for Kepler and TESS light-curve products."""

    def __init__(
        self,
        network_config: NetworkConfig | None = None,
        search_backend: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.network_config = network_config or NetworkConfig()
        self._search_backend = search_backend or _default_lightkurve_search
        self._sleep_fn = sleep_fn

    def search_lightcurves(
        self,
        target_id: str,
        mission: str,
        mission_cfg: MissionDownloadConfig,
    ) -> list[SearchResultItem]:
        """Search MAST for all matching light-curve products for a target star."""
        mission_norm = mission.strip().lower()
        prefix = "KIC" if mission_norm == "kepler" else "TIC"
        target_query = f"{prefix} {target_id}"

        search_kwargs: dict[str, Any] = {
            "target": target_query,
            "mission": "Kepler" if mission_norm == "kepler" else "TESS",
        }
        if mission_cfg.author:
            search_kwargs["author"] = mission_cfg.author

        if mission_cfg.exptime is not None:
            search_kwargs["exptime"] = mission_cfg.exptime
        elif mission_cfg.cadence != "any":
            search_kwargs["exptime"] = mission_cfg.cadence

        if mission_norm == "kepler" and mission_cfg.quarters:
            search_kwargs["quarter"] = mission_cfg.quarters
        elif mission_norm == "tess" and mission_cfg.sectors:
            search_kwargs["sector"] = mission_cfg.sectors

        configure_mast_timeout(self.network_config.timeout_seconds)
        search_result = retry_with_backoff(
            fn=lambda: self._search_backend(**search_kwargs),
            max_retries=self.network_config.max_retries,
            base_seconds=self.network_config.backoff_base_seconds,
            max_seconds=self.network_config.backoff_max_seconds,
            operation_name=f"MAST search ({target_query})",
            sleep_fn=self._sleep_fn,
        )

        if self.network_config.rate_limit_delay_seconds > 0:
            self._sleep_fn(self.network_config.rate_limit_delay_seconds)

        if search_result is None or len(search_result) == 0:
            return []

        return self._normalize_search_results(
            search_result=search_result,
            target_id=target_id,
            target_name=target_query,
            mission=mission,
            mission_cfg=mission_cfg,
        )

    def _normalize_search_results(
        self,
        search_result: Any,
        target_id: str,
        target_name: str,
        mission: str,
        mission_cfg: MissionDownloadConfig,
    ) -> list[SearchResultItem]:
        items: list[SearchResultItem] = []
        seen_keys: set[tuple[str, str]] = set()

        # If search_result is already a list of SearchResultItem (e.g. from unit tests), deduplicate & return
        if isinstance(search_result, list) and all(isinstance(x, SearchResultItem) for x in search_result):
            for item in search_result:
                dedup_key = (item.observation_id, item.product_filename)
                if dedup_key not in seen_keys:
                    seen_keys.add(dedup_key)
                    items.append(item)
            return items

        table = getattr(search_result, "table", None)
        if table is None:
            return items

        for idx in range(len(search_result)):
            row = table[idx]
            mission_label = _safe_str(row["mission"] if "mission" in table.colnames else "")
            quarter = _parse_int_match(_QUARTER_RE, mission_label)
            campaign = _parse_int_match(_CAMPAIGN_RE, mission_label)
            sector = _parse_int_match(_SECTOR_RE, mission_label)

            # Enforce quarter/sector filters explicitly in case backend returned unfiltered rows
            if mission.lower() == "kepler" and mission_cfg.quarters and quarter not in mission_cfg.quarters:
                continue
            if mission.lower() == "tess" and mission_cfg.sectors and sector not in mission_cfg.sectors:
                continue

            obs_id = _safe_str(
                row["obsID"]
                if "obsID" in table.colnames
                else row["obs_id"]
                if "obs_id" in table.colnames
                else ""
            )
            prod_filename = _safe_str(
                row["productFilename"]
                if "productFilename" in table.colnames
                else row["dataURI"].split("/")[-1]
                if "dataURI" in table.colnames
                else f"{mission.lower()}_{target_id}_{idx}.fits"
            )
            author = _safe_str(row["author"] if "author" in table.colnames else mission_cfg.author)
            exptime = _safe_float(row["exptime"] if "exptime" in table.colnames else None)

            dedup_key = (obs_id, prod_filename)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            items.append(
                SearchResultItem(
                    mission=mission,
                    target_id=str(target_id),
                    target_name=target_name,
                    quarter=quarter,
                    campaign=campaign,
                    sector=sector,
                    author=author,
                    cadence=mission_cfg.cadence,
                    exptime=exptime,
                    observation_id=obs_id or prod_filename,
                    product_filename=prod_filename,
                    raw_item=search_result[idx],
                )
            )
        return items

"""NASA MAST search client using Lightkurve with retry/backoff and deduplication."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from exoplanet_pipeline.config import MissionDownloadConfig, NetworkConfig
from exoplanet_pipeline.logging_config import get_logger

logger = get_logger(__name__)

_QUARTER_RE = re.compile(r"Quarter\s+(\d+)", re.IGNORECASE)
_CAMPAIGN_RE = re.compile(r"Campaign\s+(\d+)", re.IGNORECASE)
_SECTOR_RE = re.compile(r"Sector\s+(\d+)", re.IGNORECASE)
_KEPLER_ARCHIVE_BASE = "https://archive.stsci.edu/pub/kepler/lightcurves"
_THREAD_LOCAL = threading.local()


def get_http_session():
    """Return a per-thread pooled requests.Session for fast keep-alive HTTP transfers."""
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        import requests

        sess = requests.Session()
        _THREAD_LOCAL.session = sess
    return sess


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
    download_url: str = ""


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
    """Queries NASA MAST via Lightkurve (with fast STScI archive listing for Kepler)."""

    def __init__(
        self,
        network_config: NetworkConfig | None = None,
        search_backend: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        prefer_direct_kepler_archive: bool = True,
    ) -> None:
        self.network_config = network_config or NetworkConfig()
        self._has_custom_backend = search_backend is not None
        self._search_backend = search_backend or _default_lightkurve_search
        self._sleep_fn = sleep_fn
        self.prefer_direct_kepler_archive = prefer_direct_kepler_archive

    def _search_kepler_archive_direct(
        self,
        target_id: str,
        target_query: str,
        mission_cfg: MissionDownloadConfig,
    ) -> list[SearchResultItem] | None:
        """Fetch official Kepler FITS product listing directly from archive.stsci.edu (~1s/star)."""
        if not target_id.isdigit():
            return None
        kepid9 = target_id.zfill(9)
        dir_url = f"{_KEPLER_ARCHIVE_BASE}/{kepid9[:4]}/{kepid9}/"

        cad = (mission_cfg.cadence or "long").strip().lower()
        if cad == "long":
            suffix_re = r"_llc\.fits"
            exptime_val: float | None = 1800.0
        elif cad == "short":
            suffix_re = r"_slc\.fits"
            exptime_val = 60.0
        elif cad == "any":
            suffix_re = r"_(?:llc|slc)\.fits"
            exptime_val = None
        else:
            return None

        pattern = re.compile(rf"(kplr{re.escape(kepid9)}-(\d+){suffix_re})", re.IGNORECASE)
        timeout_s = max(10, int(self.network_config.timeout_seconds))

        def _fetch_listing() -> str | None:
            resp = get_http_session().get(dir_url, timeout=timeout_s)
            if resp.status_code == 404:
                return ""
            resp.raise_for_status()
            return resp.text

        try:
            html = retry_with_backoff(
                fn=_fetch_listing,
                max_retries=self.network_config.max_retries,
                base_seconds=self.network_config.backoff_base_seconds,
                max_seconds=self.network_config.backoff_max_seconds,
                operation_name=f"STScI archive listing ({target_query})",
                sleep_fn=self._sleep_fn,
            )
        except Exception as exc:
            logger.debug("Direct STScI listing failed for %s (%s); falling back to MAST", target_query, exc)
            return None

        if html == "":
            return []

        items: list[SearchResultItem] = []
        seen: set[str] = set()
        for fname, ts_token in pattern.findall(html):
            if fname in seen:
                continue
            seen.add(fname)
            items.append(
                SearchResultItem(
                    mission="Kepler",
                    target_id=str(target_id),
                    target_name=target_query,
                    quarter=None,  # Extracted from primary FITS header during verification
                    campaign=None,
                    sector=None,
                    author=mission_cfg.author,
                    cadence=mission_cfg.cadence,
                    exptime=exptime_val,
                    observation_id=ts_token,
                    product_filename=fname,
                    raw_item=None,
                    download_url=f"{dir_url}{fname}",
                )
            )
        return sorted(items, key=lambda x: x.product_filename)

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

        # Fast path for Kepler full-quarter downloads using official STScI archive directory listing
        if (
            not self._has_custom_backend
            and self.prefer_direct_kepler_archive
            and mission_norm == "kepler"
            and mission_cfg.quarters is None
            and (mission_cfg.author or "").strip().lower() == "kepler"
            and mission_cfg.exptime is None
        ):
            direct_items = self._search_kepler_archive_direct(
                target_id=str(target_id),
                target_query=target_query,
                mission_cfg=mission_cfg,
            )
            if direct_items is not None:
                return direct_items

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

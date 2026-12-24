"""End-to-end download orchestration, incremental updates, and summary reporting."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from exoplanet_pipeline.acquisition.dataset_ingestor import ingest_from_settings, save_ingestion_reports
from exoplanet_pipeline.acquisition.lightcurve_downloader import LightcurveDownloader
from exoplanet_pipeline.acquisition.mast_client import MastClient
from exoplanet_pipeline.acquisition.target_mapper import TargetResolver, parse_star_id
from exoplanet_pipeline.config import MissionDownloadConfig, PipelineConfig
from exoplanet_pipeline.logging_config import get_logger
from exoplanet_pipeline.storage.dataset_registry import DatasetRegistry
from exoplanet_pipeline.storage.manifest import DownloadManifest
from exoplanet_pipeline.storage.metadata_store import MetadataStore

logger = get_logger(__name__)


@dataclass
class DownloadSummary:
    """Structured summary produced after a download or incremental update run."""

    run_id: str
    mission: str
    dry_run: bool
    total_input_records: int
    unique_targets_requested: int
    new_targets: int
    previously_known_targets: int
    targets_succeeded: int
    targets_no_observations: int
    targets_failed: int
    files_downloaded: int
    files_skipped_existing: int
    files_duplicate_skipped: int
    files_failed: int
    files_planned_dry_run: int
    unresolved_input_records: int
    manifest_path: str
    summary_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DownloadManager:
    """Coordinates target mapping, incremental manifest checks, MAST search, and raw downloads."""

    def __init__(
        self,
        config: PipelineConfig,
        mast_client: MastClient | None = None,
        downloader: LightcurveDownloader | None = None,
        resolver: TargetResolver | None = None,
    ) -> None:
        self.config = config
        self.config.ensure_directories()
        self.mast_client = mast_client or MastClient(network_config=config.download.network)
        self._custom_downloader = downloader
        self.resolver = resolver

    def _get_downloader(self, mission: str) -> LightcurveDownloader:
        if self._custom_downloader is not None:
            return self._custom_downloader
        return LightcurveDownloader(
            project_root=self.config.project_root,
            raw_mission_dir=self.config.get_mission_raw_dir(mission),
            network_config=self.config.download.network,
            storage_config=self.config.download.storage,
        )

    def _build_mission_cfg(
        self,
        mission: str,
        cadence_override: str | None = None,
        quarters_override: list[int] | None = None,
        sectors_override: list[int] | None = None,
    ) -> MissionDownloadConfig:
        base = self.config.download.get_mission(mission)
        return MissionDownloadConfig(
            author=base.author,
            cadence=cadence_override or base.cadence,
            exptime=base.exptime,
            quarters=quarters_override if quarters_override is not None else base.quarters,
            sectors=sectors_override if sectors_override is not None else base.sectors,
            flux_column=base.flux_column,
        )

    def run(
        self,
        mission: str = "Kepler",
        input_path: str | Path | None = None,
        target_ids: list[str] | None = None,
        force: bool = False,
        retry_failed: bool = False,
        dry_run: bool = False,
        limit: int | None = None,
        include_uncertain: bool | None = None,
        use_archive_fallback: bool = False,
        cadence: str | None = None,
        quarters: list[int] | None = None,
        sectors: list[int] | None = None,
        show_progress: bool = True,
        workers: int = 1,
        fast_skip_completed: bool = True,
    ) -> DownloadSummary:
        """Execute initial download or incremental update for a mission."""
        run_id = self.config.generate_run_id(prefix=f"dl_{mission.lower()}")
        manifest_path = self.config.paths["manifests_dir"] / f"{mission.lower()}_manifest.csv"
        manifest = DownloadManifest(manifest_path)
        metadata_store = MetadataStore(self.config.paths["metadata_dir"], mission=mission)
        registry = DatasetRegistry(self.config.paths["manifests_dir"] / "dataset_registry.json")
        downloader = self._get_downloader(mission)
        mission_cfg = self._build_mission_cfg(
            mission=mission,
            cadence_override=cadence,
            quarters_override=quarters,
            sectors_override=sectors,
        )

        known_targets = manifest.get_known_target_ids() | metadata_store.get_known_target_ids()
        failed_targets = manifest.get_failed_target_ids() | metadata_store.get_failed_target_ids()

        target_map, total_input_records, unresolved_count = self._prepare_targets(
            mission=mission,
            input_path=input_path,
            explicit_target_ids=target_ids,
            metadata_store=metadata_store,
            retry_failed=retry_failed,
            failed_targets=failed_targets,
            limit=limit,
            include_uncertain=include_uncertain,
            use_archive_fallback=use_archive_fallback,
        )

        requested_ids = list(target_map.keys())
        new_targets = sum(1 for tid in requested_ids if tid not in known_targets)
        previously_known = len(requested_ids) - new_targets

        files_downloaded = 0
        files_skipped_existing = 0
        files_duplicate_skipped = 0
        files_failed = 0
        files_planned_dry_run = 0
        targets_succeeded = 0
        targets_no_observations = 0
        targets_failed = 0

        can_fast_skip = (
            fast_skip_completed
            and not dry_run
            and not force
            and not retry_failed
            and mission_cfg.quarters is None
            and mission_cfg.sectors is None
            and cadence is None
            and self.config.download.storage.skip_existing_valid
        )

        def _check_completed(tid: str) -> tuple[str | None, int]:
            rec = metadata_store.get_target(tid)
            if not rec:
                return None, 0
            status = str(rec.get("target_status", "")).lower()
            if status == "no_observations":
                return "no_observations", 0
            if status != "complete":
                return None, 0
            m_recs = [
                r
                for r in manifest.get_records_for_target(tid)
                if str(r.get("download_status", "")) in {"downloaded", "skipped_existing"}
            ]
            if not m_recs:
                return None, 0
            for m_rec in m_recs:
                rel_or_abs = str(m_rec.get("file_path", "")).strip()
                if not rel_or_abs:
                    return None, 0
                fpath = Path(rel_or_abs)
                if not fpath.is_absolute():
                    fpath = self.config.project_root / fpath
                if not fpath.exists() or fpath.stat().st_size == 0:
                    return None, 0
            return "complete", len(m_recs)

        pending_ids: list[str] = []
        for tid in requested_ids:
            if can_fast_skip:
                skip_state, valid_cnt = _check_completed(tid)
                if skip_state == "complete":
                    targets_succeeded += 1
                    files_skipped_existing += valid_cnt
                    continue
                if skip_state == "no_observations":
                    targets_no_observations += 1
                    continue
            pending_ids.append(tid)

        if can_fast_skip and len(pending_ids) < len(requested_ids):
            logger.info(
                "Fast-skipped %d already-completed targets (%d remaining to fetch).",
                len(requested_ids) - len(pending_ids),
                len(pending_ids),
            )

        effective_workers = max(1, int(workers))
        checkpoint_every = 5

        def _search_one(tid: str) -> tuple[str, list[Any] | None, Exception | None]:
            try:
                return tid, self.mast_client.search_lightcurves(
                    target_id=tid,
                    mission=mission,
                    mission_cfg=mission_cfg,
                ), None
            except Exception as exc:
                return tid, None, exc

        def _process_target(tid: str, items: list[Any] | None, search_exc: Exception | None) -> None:
            nonlocal files_downloaded, files_skipped_existing, files_duplicate_skipped, files_failed
            nonlocal files_planned_dry_run, targets_succeeded, targets_no_observations, targets_failed

            t_info = target_map[tid]
            planet_ids_str = ",".join(t_info["planet_ids"])
            dispositions_str = ",".join(sorted(t_info["dispositions"]))

            if search_exc is not None:
                logger.error("MAST search failed for target %s: %s", tid, search_exc)
                targets_failed += 1
                metadata_store.upsert_target(
                    {
                        "target_id": tid,
                        "target_name": t_info["target_name"],
                        "planet_ids": planet_ids_str,
                        "num_planet_records": len(t_info["planet_ids"]),
                        "dispositions": dispositions_str,
                        "has_mixed_labels": str(len(t_info["dispositions"]) > 1),
                        "target_status": "failed",
                        "num_observations_found": 0,
                        "num_files_valid": 0,
                        "num_files_failed": 1,
                        "quarters_or_sectors": "",
                        "last_error": str(search_exc),
                    }
                )
                return

            if not items:
                logger.warning("No MAST observations found for %s (%s)", t_info["target_name"], mission)
                targets_no_observations += 1
                metadata_store.upsert_target(
                    {
                        "target_id": tid,
                        "target_name": t_info["target_name"],
                        "planet_ids": planet_ids_str,
                        "num_planet_records": len(t_info["planet_ids"]),
                        "dispositions": dispositions_str,
                        "has_mixed_labels": str(len(t_info["dispositions"]) > 1),
                        "target_status": "no_observations",
                        "num_observations_found": 0,
                        "num_files_valid": 0,
                        "num_files_failed": 0,
                        "quarters_or_sectors": "",
                        "last_error": "No matching MAST observations",
                    }
                )
                return

            outcomes = downloader.download_items(
                items=items,
                planet_ids=planet_ids_str,
                manifest=manifest,
                force=force,
                dry_run=dry_run,
                workers=effective_workers,
            )

            valid_for_target = 0
            failed_for_target = 0
            last_err = ""
            obs_tags: set[str] = set()

            for item, outcome in zip(items, outcomes):
                q_val = item.quarter if item.quarter is not None else outcome.record.quarter
                s_val = item.sector if item.sector is not None else outcome.record.sector
                if q_val is not None and str(q_val) != "":
                    obs_tags.add(f"Q{q_val}")
                elif s_val is not None and str(s_val) != "":
                    obs_tags.add(f"S{s_val}")

                if not dry_run:
                    manifest.upsert(outcome.record)

                if outcome.action == "downloaded":
                    files_downloaded += 1
                    valid_for_target += 1
                elif outcome.action == "skipped_existing":
                    files_skipped_existing += 1
                    valid_for_target += 1
                elif outcome.action == "duplicate_skipped":
                    files_duplicate_skipped += 1
                    valid_for_target += 1
                elif outcome.action == "dry_run":
                    files_planned_dry_run += 1
                else:
                    files_failed += 1
                    failed_for_target += 1
                    last_err = outcome.record.error_message

            if dry_run:
                return

            if failed_for_target > 0 and valid_for_target == 0:
                t_status = "failed"
                targets_failed += 1
            elif failed_for_target > 0:
                t_status = "partial_failure"
                targets_failed += 1
            else:
                t_status = "complete"
                targets_succeeded += 1

            metadata_store.upsert_target(
                {
                    "target_id": tid,
                    "target_name": t_info["target_name"],
                    "planet_ids": planet_ids_str,
                    "num_planet_records": len(t_info["planet_ids"]),
                    "dispositions": dispositions_str,
                    "has_mixed_labels": str(len(t_info["dispositions"]) > 1),
                    "target_status": t_status,
                    "num_observations_found": len(items),
                    "num_files_valid": valid_for_target,
                    "num_files_failed": failed_for_target,
                    "quarters_or_sectors": ",".join(sorted(obs_tags)),
                    "last_error": last_err,
                }
            )

        pbar = tqdm(
            total=len(pending_ids),
            desc=f"Downloading {mission}",
            unit="target",
            disable=not show_progress,
        )
        try:
            processed_count = 0
            batch_size = effective_workers if effective_workers > 1 else 1
            for start in range(0, len(pending_ids), batch_size):
                batch_tids = pending_ids[start : start + batch_size]
                if effective_workers > 1 and len(batch_tids) > 1:
                    with ThreadPoolExecutor(max_workers=min(effective_workers, len(batch_tids))) as pool:
                        searched_batch = list(pool.map(_search_one, batch_tids))
                else:
                    searched_batch = [_search_one(t) for t in batch_tids]

                for tid, items, search_exc in searched_batch:
                    _process_target(tid, items, search_exc)
                    processed_count += 1
                    pbar.update(1)
                    if not dry_run and processed_count % checkpoint_every == 0:
                        manifest.save()
                        metadata_store.save()
        finally:
            pbar.close()
            if not dry_run:
                manifest.save()
                metadata_store.save()

        summary_path = self.config.paths["manifests_dir"] / f"{run_id}_summary.json"
        summary = DownloadSummary(
            run_id=run_id,
            mission=mission,
            dry_run=dry_run,
            total_input_records=total_input_records,
            unique_targets_requested=len(requested_ids),
            new_targets=new_targets,
            previously_known_targets=previously_known,
            targets_succeeded=targets_succeeded,
            targets_no_observations=targets_no_observations,
            targets_failed=targets_failed,
            files_downloaded=files_downloaded,
            files_skipped_existing=files_skipped_existing,
            files_duplicate_skipped=files_duplicate_skipped,
            files_failed=files_failed,
            files_planned_dry_run=files_planned_dry_run,
            unresolved_input_records=unresolved_count,
            manifest_path=str(manifest_path),
            summary_path=str(summary_path),
        )

        if not dry_run:
            manifest.save()
            metadata_store.save()
            self.config.save_snapshot(run_id=run_id)
            with summary_path.open("w", encoding="utf-8") as handle:
                json.dump(summary.to_dict(), handle, indent=2)
            registry.register_run(
                run_id=run_id,
                mission=mission,
                action="download" if input_path else "update",
                summary=summary.to_dict(),
                input_path=str(input_path) if input_path else None,
            )

        logger.info(
            "Download summary (%s, dry_run=%s): targets=%d (new=%d, known=%d), "
            "downloaded=%d, skipped_existing=%d, duplicates=%d, failed_files=%d, failed_targets=%d",
            mission,
            dry_run,
            summary.unique_targets_requested,
            new_targets,
            previously_known,
            files_downloaded,
            files_skipped_existing,
            files_duplicate_skipped,
            files_failed,
            targets_failed,
        )
        return summary

    def _prepare_targets(
        self,
        mission: str,
        input_path: str | Path | None,
        explicit_target_ids: list[str] | None,
        metadata_store: MetadataStore,
        retry_failed: bool,
        failed_targets: set[str],
        limit: int | None,
        include_uncertain: bool | None,
        use_archive_fallback: bool,
    ) -> tuple[dict[str, dict[str, Any]], int, int]:
        id_type = "KIC" if mission.lower() == "kepler" else "TIC"
        target_map: dict[str, dict[str, Any]] = {}
        total_records = 0
        unresolved_count = 0

        if input_path is not None:
            result = ingest_from_settings(
                input_path=input_path,
                settings=self.config.settings,
                mission=mission,
                resolver=self.resolver,
                use_archive_fallback=use_archive_fallback,
            )
            save_ingestion_reports(result, self.config.paths["metadata_dir"], prefix=mission.lower())
            df = result.catalog_df
            total_records = len(df)
            unresolved_count = int(df["target_id"].isna().sum())

            allow_uncertain = (
                include_uncertain
                if include_uncertain is not None
                else self.config.settings.dataset.label_mapping.include_uncertain
            )
            if not allow_uncertain and "binary_label" in df.columns:
                # Filter out uncertain CANDIDATE (-1) unless explicitly requested, keeping resolved targets
                eligible_df = df[df["target_id"].notna() & (df["binary_label"].isin([0, 1]) | df["binary_label"].isna())]
            else:
                eligible_df = df[df["target_id"].notna()]

            for _, row in eligible_df.iterrows():
                tid = str(row["target_id"])
                entry = target_map.setdefault(
                    tid,
                    {
                        "target_name": f"{id_type} {tid}",
                        "planet_ids": [],
                        "dispositions": set(),
                    },
                )
                pid = row.get("planet_id")
                if pid is not None and not pd.isna(pid) and str(pid) not in entry["planet_ids"]:
                    entry["planet_ids"].append(str(pid))
                disp = row.get("disposition")
                if disp is not None and not pd.isna(disp):
                    entry["dispositions"].add(str(disp))

        elif explicit_target_ids:
            for raw_tid in explicit_target_ids:
                parsed, reason = parse_star_id(raw_tid, id_type)
                if parsed is None:
                    raise ValueError(f"Invalid {id_type} target ID '{raw_tid}': {reason}")
                target_map[parsed] = {
                    "target_name": f"{id_type} {parsed}",
                    "planet_ids": [],
                    "dispositions": set(),
                }
            total_records = len(target_map)
        else:
            # Incremental update from previously registered metadata store targets
            existing_df = metadata_store.to_dataframe()
            for _, row in existing_df.iterrows():
                tid = str(row["target_id"])
                target_map[tid] = {
                    "target_name": str(row.get("target_name") or f"{id_type} {tid}"),
                    "planet_ids": [p for p in str(row.get("planet_ids", "")).split(",") if p],
                    "dispositions": {d for d in str(row.get("dispositions", "")).split(",") if d},
                }
            total_records = len(target_map)

        if explicit_target_ids and input_path is not None:
            parsed_filter: set[str] = set()
            for raw_tid in explicit_target_ids:
                parsed, reason = parse_star_id(raw_tid, id_type)
                if parsed is None:
                    raise ValueError(f"Invalid {id_type} target ID '{raw_tid}': {reason}")
                parsed_filter.add(parsed)
            target_map = {k: v for k, v in target_map.items() if k in parsed_filter}

        if retry_failed:
            target_map = {k: v for k, v in target_map.items() if k in failed_targets}

        if limit is not None and limit > 0:
            limited_keys = list(target_map.keys())[:limit]
            target_map = {k: target_map[k] for k in limited_keys}

        return target_map, total_records, unresolved_count

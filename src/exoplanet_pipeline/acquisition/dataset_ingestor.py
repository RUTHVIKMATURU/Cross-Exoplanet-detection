"""Flexible dataset ingestion, column/label mapping, reporting, and balanced sampling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from exoplanet_pipeline.acquisition.target_mapper import TargetResolver, resolve_targets
from exoplanet_pipeline.config import DatasetConfig, LabelMappingConfig, SettingsConfig
from exoplanet_pipeline.logging_config import get_logger

logger = get_logger(__name__)

_CANONICAL_NUMERIC_FIELDS = (
    "orbital_period",
    "transit_epoch",
    "transit_duration",
    "transit_depth",
    "planet_radius",
    "stellar_radius",
    "stellar_teff",
    "ra",
    "dec",
)


@dataclass
class IngestionResult:
    """Container holding ingested catalog records and audit reports."""

    catalog_df: pd.DataFrame
    raw_df: pd.DataFrame
    matched_columns: dict[str, str | None]
    mapping_report_df: pd.DataFrame
    unresolved_targets_df: pd.DataFrame
    summary: dict[str, Any]


def load_raw_catalog(input_path: str | Path, comment_char: str = "#") -> pd.DataFrame:
    """Load a CSV, TSV, or Excel planet catalog while preserving raw identifier strings."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        df = pd.read_csv(path, comment=comment_char, dtype=str, keep_default_na=True)
    elif suffix == ".tsv":
        df = pd.read_csv(path, sep="\t", comment=comment_char, dtype=str, keep_default_na=True)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path, dtype=str)
    else:
        raise ValueError(f"Unsupported input file format '{suffix}'. Use CSV, TSV, or Excel.")

    df.columns = [str(col).strip() for col in df.columns]
    logger.info("Loaded %d raw rows and %d columns from %s", len(df), len(df.columns), path)
    return df


def _find_matching_column(columns: list[str], aliases: list[str]) -> str | None:
    col_set = set(columns)
    for alias in aliases:
        if alias in col_set:
            return alias
    lower_map = {col.lower(): col for col in columns}
    for alias in aliases:
        matched = lower_map.get(alias.lower())
        if matched is not None:
            return matched
    return None


def map_columns(
    raw_df: pd.DataFrame,
    column_mapping: dict[str, list[str]],
) -> tuple[pd.DataFrame, dict[str, str | None]]:
    """Map flexible input columns to canonical names while preserving raw identifiers."""
    columns = list(raw_df.columns)
    matched_columns: dict[str, str | None] = {}
    mapped = pd.DataFrame(index=raw_df.index)
    mapped["source_row_index"] = raw_df.index.astype(int)

    for canonical, aliases in column_mapping.items():
        source_col = _find_matching_column(columns, aliases)
        matched_columns[canonical] = source_col
        if source_col is not None:
            mapped[canonical] = raw_df[source_col]
        else:
            mapped[canonical] = pd.NA

    # Explicitly preserve original raw identifier and label values before normalization
    for preserved in ("planet_id", "koi_id", "toi_id", "kic_id", "tic_id", "label"):
        if preserved in mapped.columns:
            mapped[f"raw_{preserved}"] = mapped[preserved]
        else:
            mapped[preserved] = pd.NA
            mapped[f"raw_{preserved}"] = pd.NA

    # Ensure planet_id always falls back cleanly to koi_id or toi_id if not explicitly mapped,
    # while keeping raw_planet_id untouched for traceability.
    if mapped["planet_id"].isna().all():
        if not mapped["koi_id"].isna().all():
            mapped["planet_id"] = mapped["koi_id"]
        elif not mapped["toi_id"].isna().all():
            mapped["planet_id"] = mapped["toi_id"]

    for num_field in _CANONICAL_NUMERIC_FIELDS:
        if num_field not in mapped.columns:
            mapped[num_field] = pd.NA
        mapped[num_field] = pd.to_numeric(mapped[num_field], errors="coerce")

    # Standardize transit duration units: Kepler/TESS catalog durations are in hours
    mapped["transit_duration_hours"] = mapped["transit_duration"]
    mapped["transit_duration_days"] = mapped["transit_duration"] / 24.0

    return mapped, matched_columns


def normalize_labels(
    df: pd.DataFrame,
    label_mapping: LabelMappingConfig,
) -> pd.DataFrame:
    """Convert raw disposition labels to binary_label (1, 0, -1 for uncertain, NA for unknown)."""
    out = df.copy()
    pos_set = {lbl.strip().upper() for lbl in label_mapping.positive_labels}
    neg_set = {lbl.strip().upper() for lbl in label_mapping.negative_labels}
    unc_set = {lbl.strip().upper() for lbl in label_mapping.uncertain_labels}

    dispositions: list[str | None] = []
    binary_labels: list[int | pd.api.extensions.ExtensionArray] = []
    eligible: list[bool] = []

    for val in out["label"]:
        if val is None or pd.isna(val):
            dispositions.append(None)
            binary_labels.append(pd.NA)
            eligible.append(False)
            continue

        norm = str(val).strip().upper()
        dispositions.append(norm)
        if norm in pos_set:
            binary_labels.append(1)
            eligible.append(True)
        elif norm in neg_set:
            binary_labels.append(0)
            eligible.append(True)
        elif norm in unc_set:
            binary_labels.append(-1)
            eligible.append(bool(label_mapping.include_uncertain))
        else:
            binary_labels.append(pd.NA)
            eligible.append(False)

    out["disposition"] = dispositions
    out["binary_label"] = pd.Series(binary_labels, index=out.index, dtype="Int64")
    out["is_training_eligible"] = eligible
    return out


def _annotate_target_group_stats(df: pd.DataFrame, mission: str) -> pd.DataFrame:
    """Add multi-planet star counts, mixed-label flags, and long-period baseline flags."""
    out = df.copy()
    out["mission"] = mission

    # Flag periods longer than typical Kepler ~1470d baseline where multi-transit folding fails
    baseline_days = 1500.0 if mission.lower() == "kepler" else 365.0
    out["period_exceeds_baseline"] = out["orbital_period"].notna() & (out["orbital_period"] > baseline_days)

    resolved_mask = out["target_id"].notna()
    target_counts = out.loc[resolved_mask].groupby("target_id")["target_id"].transform("count")
    out["records_on_target"] = 0
    out.loc[resolved_mask, "records_on_target"] = target_counts.astype(int)

    # Identify stars hosting records with different dispositions (e.g. CONFIRMED + FALSE POSITIVE)
    mixed_targets: set[str] = set()
    for tid, grp in out.loc[resolved_mask].groupby("target_id"):
        unique_disps = {d for d in grp["disposition"].dropna()}
        if len(unique_disps) > 1:
            mixed_targets.add(str(tid))
    out["has_mixed_labels_on_target"] = out["target_id"].isin(mixed_targets)
    return out


def ingest_dataset(
    input_path: str | Path,
    dataset_config: DatasetConfig,
    mission: str = "Kepler",
    resolver: TargetResolver | None = None,
    use_archive_fallback: bool = False,
) -> IngestionResult:
    """Ingest a CSV/Excel catalog, map columns/labels, resolve target IDs, and build reports."""
    raw_df = load_raw_catalog(input_path, comment_char=dataset_config.comment_char)
    mapped_df, matched_columns = map_columns(raw_df, dataset_config.column_mapping)
    labeled_df = normalize_labels(mapped_df, dataset_config.label_mapping)
    resolved_df = resolve_targets(
        labeled_df,
        mission=mission,
        resolver=resolver,
        use_archive_fallback=use_archive_fallback,
    )
    catalog_df = _annotate_target_group_stats(resolved_df, mission=mission)

    report_cols = [
        "source_row_index",
        "planet_id",
        "koi_id",
        "toi_id",
        "raw_kic_id",
        "raw_tic_id",
        "target_id",
        "target_id_type",
        "target_name",
        "disposition",
        "binary_label",
        "is_training_eligible",
        "mapping_status",
        "mapping_source",
        "mapping_notes",
        "records_on_target",
        "has_mixed_labels_on_target",
        "period_exceeds_baseline",
    ]
    available_report_cols = [c for c in report_cols if c in catalog_df.columns]
    mapping_report_df = catalog_df[available_report_cols].copy()
    unresolved_targets_df = mapping_report_df[mapping_report_df["target_id"].isna()].copy()

    disp_counts = {
        str(k): int(v)
        for k, v in catalog_df["disposition"].fillna("MISSING").value_counts().items()
    }
    status_counts = {
        str(k): int(v)
        for k, v in catalog_df["mapping_status"].value_counts().items()
    }
    resolved_targets = catalog_df["target_id"].dropna()
    multi_target_count = int(
        (catalog_df.loc[catalog_df["target_id"].notna()].groupby("target_id").size() > 1).sum()
    )
    mixed_label_stars = int(
        catalog_df.loc[catalog_df["has_mixed_labels_on_target"], "target_id"].nunique()
    )

    summary: dict[str, Any] = {
        "input_path": str(Path(input_path)),
        "mission": mission,
        "total_records": int(len(catalog_df)),
        "unique_resolved_targets": int(resolved_targets.nunique()),
        "unresolved_records": int(len(unresolved_targets_df)),
        "multi_planet_targets": multi_target_count,
        "mixed_label_targets": mixed_label_stars,
        "training_eligible_records": int(catalog_df["is_training_eligible"].sum()),
        "positive_records": int((catalog_df["binary_label"] == 1).sum()),
        "negative_records": int((catalog_df["binary_label"] == 0).sum()),
        "uncertain_records": int((catalog_df["binary_label"] == -1).sum()),
        "missing_ephemeris_records": int(
            (catalog_df["orbital_period"].isna() | catalog_df["transit_epoch"].isna()).sum()
        ),
        "period_exceeds_baseline_records": int(catalog_df["period_exceeds_baseline"].sum()),
        "disposition_counts": disp_counts,
        "mapping_status_counts": status_counts,
        "matched_columns": matched_columns,
    }

    return IngestionResult(
        catalog_df=catalog_df,
        raw_df=raw_df,
        matched_columns=matched_columns,
        mapping_report_df=mapping_report_df,
        unresolved_targets_df=unresolved_targets_df,
        summary=summary,
    )


def save_ingestion_reports(
    result: IngestionResult,
    output_dir: str | Path,
    prefix: str = "kepler",
) -> dict[str, Path]:
    """Persist ingested catalog, mapping report, unresolved-target report, and JSON summary."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "catalog": out_dir / f"{prefix}_ingested_catalog.csv",
        "mapping_report": out_dir / f"{prefix}_mapping_report.csv",
        "unresolved_targets": out_dir / f"{prefix}_unresolved_targets.csv",
        "summary": out_dir / f"{prefix}_ingestion_summary.json",
    }

    result.catalog_df.to_csv(paths["catalog"], index=False)
    result.mapping_report_df.to_csv(paths["mapping_report"], index=False)
    result.unresolved_targets_df.to_csv(paths["unresolved_targets"], index=False)
    with paths["summary"].open("w", encoding="utf-8") as handle:
        json.dump(result.summary, handle, indent=2)

    logger.info("Saved ingestion reports to %s (prefix=%s)", out_dir, prefix)
    return paths


def create_balanced_sample(
    result: IngestionResult,
    n_positive: int = 200,
    n_negative: int = 200,
    random_seed: int = 42,
    disjoint_targets: bool = True,
    exclude_baseline_exceeded: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Create a reproducible balanced pilot sample (e.g., 200 planets + 200 non-planets).

    Returns (sampled_ingested_df, sampled_raw_df, sampling_summary).
    When disjoint_targets=True, positive and negative rows are drawn from stars that do not
    mix positive and negative dispositions so binary evaluation on the pilot set is clean.
    """
    df = result.catalog_df
    eligible = df[df["target_id"].notna() & df["is_training_eligible"]].copy()

    if exclude_baseline_exceeded:
        eligible = eligible[~eligible["period_exceeds_baseline"]].copy()

    pos_pool = eligible[eligible["binary_label"] == 1].copy()
    neg_pool = eligible[eligible["binary_label"] == 0].copy()

    if disjoint_targets:
        pos_targets = set(pos_pool["target_id"].astype(str))
        neg_targets = set(neg_pool["target_id"].astype(str))
        overlapping = pos_targets & neg_targets
        if overlapping:
            pos_pool = pos_pool[~pos_pool["target_id"].astype(str).isin(overlapping)]
            neg_pool = neg_pool[~neg_pool["target_id"].astype(str).isin(overlapping)]

    if len(pos_pool) < n_positive:
        raise ValueError(
            f"Requested {n_positive} positive samples, but only {len(pos_pool)} eligible records exist"
        )
    if len(neg_pool) < n_negative:
        raise ValueError(
            f"Requested {n_negative} negative samples, but only {len(neg_pool)} eligible records exist"
        )

    sampled_pos = pos_pool.sample(n=n_positive, random_state=random_seed)
    sampled_neg = neg_pool.sample(n=n_negative, random_state=random_seed + 1)

    sampled_ingested = (
        pd.concat([sampled_pos, sampled_neg], axis=0)
        .sort_values("source_row_index")
        .reset_index(drop=True)
    )
    row_indices = sampled_ingested["source_row_index"].tolist()
    sampled_raw = result.raw_df.loc[row_indices].reset_index(drop=True)

    sampling_summary = {
        "random_seed": random_seed,
        "disjoint_targets": disjoint_targets,
        "exclude_baseline_exceeded": exclude_baseline_exceeded,
        "total_sampled_records": int(len(sampled_ingested)),
        "positive_records": int((sampled_ingested["binary_label"] == 1).sum()),
        "negative_records": int((sampled_ingested["binary_label"] == 0).sum()),
        "unique_targets": int(sampled_ingested["target_id"].nunique()),
        "positive_unique_targets": int(sampled_pos["target_id"].nunique()),
        "negative_unique_targets": int(sampled_neg["target_id"].nunique()),
    }
    return sampled_ingested, sampled_raw, sampling_summary


def ingest_from_settings(
    input_path: str | Path,
    settings: SettingsConfig,
    mission: str | None = None,
    resolver: TargetResolver | None = None,
    use_archive_fallback: bool = False,
) -> IngestionResult:
    """Convenience wrapper around ingest_dataset using SettingsConfig."""
    effective_mission = mission or settings.project.default_mission
    return ingest_dataset(
        input_path=input_path,
        dataset_config=settings.dataset,
        mission=effective_mission,
        resolver=resolver,
        use_archive_fallback=use_archive_fallback,
    )


def main() -> None:
    """CLI entrypoint to ingest a catalog, generate reports, and optionally export a balanced sample."""
    import argparse

    from exoplanet_pipeline.config import load_config
    from exoplanet_pipeline.logging_config import setup_logging

    parser = argparse.ArgumentParser(
        description="Ingest an exoplanet catalog, map target IDs, and optionally create a balanced sample."
    )
    parser.add_argument("--input", required=True, help="Path to input CSV/TSV/Excel catalog.")
    parser.add_argument("--mission", default="Kepler", help="Mission name (Kepler or TESS).")
    parser.add_argument(
        "--archive-fallback",
        action="store_true",
        help="Query NASA Exoplanet Archive when KIC/TIC ID is missing.",
    )
    parser.add_argument("--sample-pos", type=int, default=0, help="Positive records for balanced sample.")
    parser.add_argument("--sample-neg", type=int, default=0, help="Negative records for balanced sample.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override for sampling.")
    args = parser.parse_args()

    cfg = load_config()
    cfg.ensure_directories()
    setup_logging(cfg.settings.logging, log_dir=cfg.paths["logs_dir"])

    result = ingest_from_settings(
        input_path=args.input,
        settings=cfg.settings,
        mission=args.mission,
        use_archive_fallback=args.archive_fallback,
    )
    prefix = args.mission.lower()
    saved = save_ingestion_reports(result, cfg.paths["metadata_dir"], prefix=f"{prefix}_full")

    # Save full labeled subset (binary_label in {0, 1} and resolved target_id) for convenience
    full_labeled = result.catalog_df[
        result.catalog_df["target_id"].notna() & result.catalog_df["is_training_eligible"]
    ].copy()
    full_labeled_path = cfg.paths["interim_dir"] / f"{prefix}_full_labeled.csv"
    full_labeled.to_csv(full_labeled_path, index=False)

    print(f"Full ingestion complete: {result.summary['total_records']} records, "
          f"{result.summary['unique_resolved_targets']} unique targets.")
    print(f"Mapping report: {saved['mapping_report']}")
    print(f"Full labeled catalog ({len(full_labeled)} rows): {full_labeled_path}")

    if args.sample_pos > 0 and args.sample_neg > 0:
        seed = args.seed if args.seed is not None else cfg.settings.splitting.random_seed
        sampled_ing, sampled_raw, sample_summary = create_balanced_sample(
            result,
            n_positive=args.sample_pos,
            n_negative=args.sample_neg,
            random_seed=seed,
        )
        sample_name = f"{prefix}_sample_{args.sample_pos}pos_{args.sample_neg}neg"
        raw_sample_path = cfg.paths["interim_dir"] / f"{sample_name}.csv"
        meta_sample_path = cfg.paths["metadata_dir"] / f"{sample_name}_mapped.csv"
        summary_path = cfg.paths["metadata_dir"] / f"{sample_name}_summary.json"

        sampled_raw.to_csv(raw_sample_path, index=False)
        sampled_ing.to_csv(meta_sample_path, index=False)
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(sample_summary, handle, indent=2)

        print(f"Balanced sample ({sample_summary['total_sampled_records']} rows, "
              f"{sample_summary['unique_targets']} unique targets): {raw_sample_path}")


if __name__ == "__main__":
    main()

"""Target-grouped dataset splitting and cross-mission metadata export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from exoplanet_pipeline.config import SplittingConfig
from exoplanet_pipeline.logging_config import get_logger
from exoplanet_pipeline.storage.manifest import atomic_write_csv

logger = get_logger(__name__)


def assign_target_splits(
    df: pd.DataFrame,
    splitting_config: SplittingConfig,
    mission: str,
    target_col: str = "target_id",
    label_col: str = "binary_label",
) -> pd.DataFrame:
    """Assign reproducible target-grouped train/val/test splits without cross-star leakage.

    For cross-mission evaluation:
    - Source mission (e.g., Kepler) is split by target_id into train / val / test.
    - Target mission (e.g., TESS) is NEVER mixed into training; all rows receive split='target_test'.
    """
    if df.empty:
        out = df.copy()
        out["split"] = pd.Series(dtype=str)
        return out

    if target_col not in df.columns:
        raise KeyError(f"Required grouping column '{target_col}' not found in dataset")

    out = df.copy()
    out[target_col] = out[target_col].astype(str)

    # Cross-mission protection: target domain (TESS) is strictly evaluation-only
    if mission.strip().lower() == splitting_config.target_mission.strip().lower():
        out["split"] = "target_test"
        logger.info(
            "Assigned all %d %s records (%d unique targets) to independent 'target_test' split.",
            len(out),
            mission,
            out[target_col].nunique(),
        )
        return out

    rng = np.random.default_rng(splitting_config.random_seed)

    # Compute a star-level stratification key (1 if any positive on star, else 0, else -1)
    target_groups: dict[int, list[str]] = {}
    for tid, grp in out.groupby(target_col, sort=True):
        if label_col in grp.columns:
            labels = pd.to_numeric(grp[label_col], errors="coerce").dropna().astype(int).tolist()
            if 1 in labels:
                strat_key = 1
            elif 0 in labels:
                strat_key = 0
            else:
                strat_key = -1
        else:
            strat_key = -1
        target_groups.setdefault(strat_key, []).append(str(tid))

    split_by_target: dict[str, str] = {}
    train_r = splitting_config.train_ratio
    val_r = splitting_config.val_ratio

    for strat_key in sorted(target_groups.keys()):
        tids = list(target_groups[strat_key])
        rng.shuffle(tids)
        n = len(tids)
        if n == 1:
            split_by_target[tids[0]] = "train"
            continue
        if n == 2:
            split_by_target[tids[0]] = "train"
            split_by_target[tids[1]] = "test" if splitting_config.test_ratio > 0 else "val"
            continue

        n_train = max(1, int(round(n * train_r)))
        n_val = int(round(n * val_r))
        if splitting_config.val_ratio > 0 and n_val == 0 and (n - n_train) >= 2:
            n_val = 1
        if n_train + n_val >= n:
            n_train = max(1, n - max(1, n_val) - (1 if splitting_config.test_ratio > 0 else 0))
            if splitting_config.val_ratio > 0 and n_train + n_val >= n:
                n_val = max(0, n - n_train - 1)

        for tid in tids[:n_train]:
            split_by_target[tid] = "train"
        for tid in tids[n_train : n_train + n_val]:
            split_by_target[tid] = "val"
        for tid in tids[n_train + n_val :]:
            split_by_target[tid] = "test"

    out["split"] = out[target_col].map(split_by_target)
    verify_no_target_leakage(out, target_col=target_col)
    return out


def verify_no_target_leakage(df: pd.DataFrame, target_col: str = "target_id") -> None:
    """Raise AssertionError if any target_id appears in more than one split."""
    if df.empty or "split" not in df.columns:
        return
    splits_per_target = df.groupby(target_col)["split"].nunique()
    leaked = splits_per_target[splits_per_target > 1]
    if not leaked.empty:
        raise AssertionError(f"Target leakage detected across splits for targets: {leaked.index.tolist()}")


def save_split_metadata(
    df: pd.DataFrame,
    output_dir: str | Path,
    mission: str,
    run_id: str,
    target_col: str = "target_id",
    label_col: str = "binary_label",
) -> dict[str, Path]:
    """Save split assignments, per-split class distribution report, and JSON summary."""
    verify_no_target_leakage(df, target_col=target_col)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    keep_cols = [
        c
        for c in (
            "run_id",
            "mission",
            target_col,
            "planet_id",
            "quarter",
            "sector",
            label_col,
            "split",
            "processed_npz_path",
        )
        if c in df.columns
    ]
    assignments_path = out / "split_assignments.csv"
    atomic_write_csv(df[keep_cols], assignments_path)

    dist_rows: list[dict[str, Any]] = []
    for split_name, grp in df.groupby("split", sort=True):
        labels = pd.to_numeric(grp[label_col], errors="coerce") if label_col in grp.columns else pd.Series(dtype=float)
        dist_rows.append(
            {
                "split": str(split_name),
                "total_samples": int(len(grp)),
                "unique_targets": int(grp[target_col].nunique()),
                "positive_count": int((labels == 1).sum()),
                "negative_count": int((labels == 0).sum()),
                "unlabeled_or_uncertain": int((~(labels.isin([0, 1]))).sum()),
            }
        )
    dist_df = pd.DataFrame(dist_rows)
    dist_path = out / "split_class_distribution.csv"
    atomic_write_csv(dist_df, dist_path)

    summary = {
        "run_id": run_id,
        "mission": mission,
        "total_samples": int(len(df)),
        "unique_targets": int(df[target_col].nunique()),
        "splits": dist_rows,
    }
    summary_path = out / "split_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return {
        "split_assignments": assignments_path,
        "split_class_distribution": dist_path,
        "split_summary": summary_path,
    }

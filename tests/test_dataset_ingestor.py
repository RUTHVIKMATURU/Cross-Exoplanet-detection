"""Offline unit tests for flexible dataset ingestion, reporting, and balanced sampling."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from exoplanet_pipeline.acquisition.dataset_ingestor import (
    create_balanced_sample,
    ingest_dataset,
    save_ingestion_reports,
)
from exoplanet_pipeline.acquisition.target_mapper import LocalCatalogResolver
from exoplanet_pipeline.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_ingest_csv_with_comments_missing_columns_and_multi_koi(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic_koi.csv"
    csv_path.write_text(
        "# Synthetic NASA Exoplanet Archive header\n"
        "# Another comment line\n"
        "kepid,kepoi_name,kepler_name,koi_disposition,koi_period,koi_time0bk,koi_duration\n"
        "10797460,K00752.01,Kepler-227 b,CONFIRMED,9.488,170.53,2.95\n"
        "10797460,K00752.02,,FALSE POSITIVE,54.418,162.51,4.50\n"
        ",K00753.01,,CANDIDATE,19.899,175.85,1.78\n"
        ",K99999.01,,FALSE POSITIVE,3.14,130.0,2.40\n",
        encoding="utf-8",
    )

    cfg = load_config(project_root=PROJECT_ROOT)
    resolver = LocalCatalogResolver({"K00753.01": "10811496"})
    result = ingest_dataset(csv_path, cfg.settings.dataset, mission="Kepler", resolver=resolver)

    assert len(result.catalog_df) == 4
    assert result.summary["unique_resolved_targets"] == 2
    assert result.summary["unresolved_records"] == 1
    assert result.summary["multi_planet_targets"] == 1
    assert result.summary["mixed_label_targets"] == 1

    # Verify original identifiers preserved and duration converted to days
    assert result.catalog_df.loc[0, "planet_id"] == "K00752.01"
    assert result.catalog_df.loc[0, "raw_label"] == "CONFIRMED"
    assert result.catalog_df.loc[0, "binary_label"] == 1
    assert abs(result.catalog_df.loc[0, "transit_duration_days"] - (2.95 / 24.0)) < 1e-6

    # Missing optional columns like planet_radius don't crash
    assert "planet_radius" in result.catalog_df.columns
    assert result.catalog_df["planet_radius"].isna().all()

    saved = save_ingestion_reports(result, tmp_path / "reports", prefix="test")
    assert saved["mapping_report"].exists()
    assert saved["unresolved_targets"].exists()
    unresolved_df = pd.read_csv(saved["unresolved_targets"])
    assert len(unresolved_df) == 1
    assert unresolved_df.loc[0, "koi_id"] == "K99999.01"


def test_create_balanced_sample_disjoint_targets(tmp_path: Path) -> None:
    rows = ["# header\nkepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_duration\n"]
    for i in range(15):
        rows.append(f"{1000 + i},K000{i:02d}.01,CONFIRMED,{5.0 + i},150.0,3.0\n")
    for i in range(15):
        rows.append(f"{2000 + i},K010{i:02d}.01,FALSE POSITIVE,{7.0 + i},160.0,4.0\n")
    # Add a mixed-label star (shared kepid=1000) and an ultra-long period star
    rows.append("1000,K00000.02,FALSE POSITIVE,10.0,151.0,2.5\n")
    rows.append("3000,K09999.01,CONFIRMED,5000.0,200.0,5.0\n")

    csv_path = tmp_path / "sample_pool.csv"
    csv_path.write_text("".join(rows), encoding="utf-8")

    cfg = load_config(project_root=PROJECT_ROOT)
    result = ingest_dataset(csv_path, cfg.settings.dataset, mission="Kepler")
    sampled_ing, sampled_raw, summary = create_balanced_sample(
        result,
        n_positive=10,
        n_negative=10,
        random_seed=42,
        disjoint_targets=True,
        exclude_baseline_exceeded=True,
    )

    assert len(sampled_ing) == 20
    assert len(sampled_raw) == 20
    assert summary["positive_records"] == 10
    assert summary["negative_records"] == 10
    pos_targets = set(sampled_ing.loc[sampled_ing["binary_label"] == 1, "target_id"])
    neg_targets = set(sampled_ing.loc[sampled_ing["binary_label"] == 0, "target_id"])
    assert pos_targets.isdisjoint(neg_targets)
    assert "3000" not in pos_targets

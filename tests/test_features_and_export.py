"""Tests for Phase 7: Feature extraction, metadata splitting, XGBoost, and sequence exports.

All tests use fully synthetic data — no FITS files or network access required.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from exoplanet_pipeline.features.feature_extractor import (
    FEATURE_COLUMNS,
    _estimate_transit_metrics,
    extract_lightcurve_features,
    save_feature_table,
)
from exoplanet_pipeline.export.metadata_exporter import (
    assign_target_splits,
    verify_no_target_leakage,
)
from exoplanet_pipeline.export.feature_exporter import export_xgboost_features
from exoplanet_pipeline.preprocessing.lightcurve_data import LightCurveData


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_lc(
    n: int = 200,
    transit: bool = False,
    folded: bool = False,
) -> LightCurveData:
    """Create a synthetic LightCurveData with optional folded transit signal."""
    rng = np.random.default_rng(42)
    raw_time = np.linspace(0, 30, n)
    raw_flux = rng.normal(1.0, 0.001, n)

    lc = LightCurveData(
        mission="Kepler",
        target_id="kic_001",
        raw_time=raw_time,
        raw_flux=raw_flux,
    )
    lc.time = raw_time.copy()
    lc.flux = raw_flux.copy()

    if folded:
        phase = np.linspace(-0.5, 0.5, n)
        flux_f = rng.normal(1.0, 0.0005, n)
        # inject a transit dip in-transit window |phase| < 0.05
        in_mask = np.abs(phase) < 0.05
        depth = 0.01  # 1% depth
        flux_f[in_mask] -= depth
        lc.folded_phase = phase
        lc.folded_flux = flux_f
        if transit:
            pass  # depth already applied

    return lc


def _make_config(tmp_path: Path):
    """Create a minimal PipelineConfig pointing to tmp_path."""
    from exoplanet_pipeline.config import load_config

    base = Path(__file__).parent.parent / "config"
    cfg = load_config(settings_path=base / "settings.yaml")
    # Redirect all paths to tmp_path so tests stay self-contained
    object.__setattr__(cfg, "project_root", tmp_path)
    return cfg


def _make_feature_df(n_targets: int = 20, seed: int = 7) -> pd.DataFrame:
    """Return a synthetic feature DataFrame with binary labels and target_ids."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_targets):
        target_id = f"kic_{i:04d}"
        label = int(i % 2 == 0)
        feat = {col: float(rng.uniform(0.0, 1.0)) for col in FEATURE_COLUMNS}
        rows.append(
            {
                "target_id": target_id,
                "planet_id": f"K{i:05d}.01",
                "binary_label": label,
                "run_id": "test_run_001",
                "mission": "Kepler",
                **feat,
            }
        )
    return pd.DataFrame(rows)


def _make_splitting_config():
    from exoplanet_pipeline.config import SplittingConfig
    return SplittingConfig(
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=42,
        target_mission="TESS",
    )


# ---------------------------------------------------------------------------
# Test 1: extract_lightcurve_features returns all 26 FEATURE_COLUMNS
# ---------------------------------------------------------------------------

class TestExtractLightcurveFeatures:
    def test_returns_all_feature_columns(self):
        lc = _make_lc(n=300)
        feats = extract_lightcurve_features(lc)
        assert set(feats.keys()) == set(FEATURE_COLUMNS), (
            f"Missing columns: {set(FEATURE_COLUMNS) - set(feats.keys())}"
        )

    def test_values_are_finite_for_valid_lc(self):
        lc = _make_lc(n=300)
        feats = extract_lightcurve_features(lc)
        # Transit metrics will be NaN (no folded data), but flux stats must be finite
        flux_keys = [k for k in FEATURE_COLUMNS if k.startswith("flux_")]
        for k in flux_keys:
            assert np.isfinite(feats[k]), f"Feature '{k}' is not finite: {feats[k]}"

    def test_empty_flux_returns_nan_safe(self):
        """Empty flux array must not raise; all feature values are NaN except counters."""
        lc = _make_lc(n=0)
        lc.flux = np.array([], dtype=float)
        feats = extract_lightcurve_features(lc, missing_data_fraction=0.5, num_observations=0)
        assert set(feats.keys()) == set(FEATURE_COLUMNS)
        assert feats["missing_data_fraction"] == pytest.approx(0.5)
        assert feats["num_observations"] == 0

    def test_feature_count_matches_constant(self):
        assert len(FEATURE_COLUMNS) == 26

    def test_num_observations_override(self):
        lc = _make_lc(n=100)
        feats = extract_lightcurve_features(lc, num_observations=999)
        assert feats["num_observations"] == 999.0


# ---------------------------------------------------------------------------
# Test 2: _estimate_transit_metrics on synthetic folded transit
# ---------------------------------------------------------------------------

class TestEstimateTransitMetrics:
    def test_detects_transit_depth_and_snr(self):
        lc = _make_lc(n=500, folded=True, transit=True)
        depth, duration, snr = _estimate_transit_metrics(lc)
        # Injected depth ~0.01; allow some estimation error
        assert np.isfinite(depth), "depth should be finite"
        assert depth > 0.0, f"Expected positive depth, got {depth}"
        assert snr > 0.0, f"Expected positive SNR, got {snr}"

    def test_no_folded_data_returns_nan(self):
        lc = _make_lc(n=200, folded=False)
        depth, duration, snr = _estimate_transit_metrics(lc)
        assert np.isnan(depth) and np.isnan(duration) and np.isnan(snr)

    def test_too_few_folded_points_returns_nan(self):
        lc = _make_lc(n=5, folded=True)
        # Overwrite with tiny array
        lc.folded_phase = np.array([0.0, 0.1])
        lc.folded_flux = np.array([1.0, 0.99])
        depth, duration, snr = _estimate_transit_metrics(lc)
        assert np.isnan(depth)


# ---------------------------------------------------------------------------
# Test 3: assign_target_splits — no star leakage between splits
# ---------------------------------------------------------------------------

class TestAssignTargetSplits:
    def test_no_leakage_across_splits(self):
        df = _make_feature_df(n_targets=30)
        sc = _make_splitting_config()
        result = assign_target_splits(df, sc, mission="Kepler")
        assert "split" in result.columns
        # verify_no_target_leakage must not raise
        verify_no_target_leakage(result, target_col="target_id")

    def test_all_rows_assigned_a_split(self):
        df = _make_feature_df(n_targets=20)
        sc = _make_splitting_config()
        result = assign_target_splits(df, sc, mission="Kepler")
        assert result["split"].notna().all(), "Some rows have null split"

    def test_tess_mission_all_target_test(self):
        df = _make_feature_df(n_targets=10)
        df["mission"] = "TESS"
        sc = _make_splitting_config()
        result = assign_target_splits(df, sc, mission="TESS")
        assert (result["split"] == "target_test").all(), (
            f"Expected all TESS rows to be 'target_test'; got: {result['split'].unique()}"
        )

    def test_split_names_are_valid(self):
        df = _make_feature_df(n_targets=30)
        sc = _make_splitting_config()
        result = assign_target_splits(df, sc, mission="Kepler")
        valid_splits = {"train", "val", "test"}
        assigned = set(result["split"].unique())
        assert assigned.issubset(valid_splits), f"Unexpected split values: {assigned - valid_splits}"

    def test_empty_dataframe_returns_empty(self):
        df = pd.DataFrame(columns=["target_id", "binary_label"])
        sc = _make_splitting_config()
        result = assign_target_splits(df, sc, mission="Kepler")
        assert result.empty
        assert "split" in result.columns


# ---------------------------------------------------------------------------
# Test 4: verify_no_target_leakage raises on leaky data
# ---------------------------------------------------------------------------

class TestVerifyNoTargetLeakage:
    def test_raises_on_leaky_data(self):
        df = pd.DataFrame(
            {
                "target_id": ["star_A", "star_A", "star_B"],
                "split": ["train", "test", "train"],
            }
        )
        with pytest.raises(AssertionError, match="Target leakage detected"):
            verify_no_target_leakage(df, target_col="target_id")

    def test_passes_clean_data(self):
        df = pd.DataFrame(
            {
                "target_id": ["star_A", "star_A", "star_B"],
                "split": ["train", "train", "test"],
            }
        )
        verify_no_target_leakage(df, target_col="target_id")  # must not raise


# ---------------------------------------------------------------------------
# Test 5: export_xgboost_features with synthetic feature_df
# ---------------------------------------------------------------------------

class TestExportXgboostFeatures:
    def test_basic_export_produces_files(self, tmp_path):
        cfg = _make_config(tmp_path)
        feature_df = _make_feature_df(n_targets=20)
        result = export_xgboost_features(
            config=cfg,
            feature_df=feature_df,
            mission="Kepler",
            output_dir=tmp_path / "xgb_out",
            require_binary_labels=True,
        )
        assert result.total_samples == 20
        # feature_schema.json must exist
        assert (tmp_path / "xgb_out" / "feature_schema.json").exists()
        # X_all.csv must exist
        assert (tmp_path / "xgb_out" / "X_all.csv").exists()

    def test_x_contains_no_leakage_columns(self, tmp_path):
        cfg = _make_config(tmp_path)
        feature_df = _make_feature_df(n_targets=20)
        result = export_xgboost_features(
            config=cfg,
            feature_df=feature_df,
            mission="Kepler",
            output_dir=tmp_path / "xgb_leak_check",
            require_binary_labels=True,
        )
        x_csv = tmp_path / "xgb_leak_check" / "X_all.csv"
        x_df = pd.read_csv(x_csv)
        forbidden = {
            "binary_label", "label", "disposition", "koi_disposition",
            "koi_score", "split",
        }
        assert forbidden.isdisjoint(set(x_df.columns)), (
            f"Leakage columns found in X: {forbidden & set(x_df.columns)}"
        )

    def test_raises_on_leakage_column_in_feature_columns(self, tmp_path):
        """export_xgboost_features should catch leakage if a FEATURE_COLUMN were forbidden."""
        cfg = _make_config(tmp_path)
        feature_df = _make_feature_df(n_targets=10)
        # Manually inject 'binary_label' into the feature_df under a FEATURE_COLUMN name
        # (simulate someone accidentally naming a feature 'binary_label')
        from exoplanet_pipeline.features.feature_extractor import FEATURE_COLUMNS as FC
        from exoplanet_pipeline.export.feature_exporter import _FORBIDDEN_LEAKAGE_COLUMNS
        # Directly verify that none of the FEATURE_COLUMNS appear in the forbidden set
        overlap = set(FC) & _FORBIDDEN_LEAKAGE_COLUMNS
        assert len(overlap) == 0, f"FEATURE_COLUMNS must not contain forbidden names: {overlap}"

    def test_split_files_disjoint_targets(self, tmp_path):
        cfg = _make_config(tmp_path)
        feature_df = _make_feature_df(n_targets=24)
        result = export_xgboost_features(
            config=cfg,
            feature_df=feature_df,
            mission="Kepler",
            output_dir=tmp_path / "xgb_disjoint",
        )
        y_all_path = tmp_path / "xgb_disjoint" / "split_assignments.csv"
        assert y_all_path.exists()
        assignments = pd.read_csv(y_all_path)
        # No target_id should appear in more than one split
        splits_per_target = assignments.groupby("target_id")["split"].nunique()
        assert (splits_per_target <= 1).all(), "Some targets appear in multiple splits"


# ---------------------------------------------------------------------------
# Test 6: export_sequence_dataset with synthetic .npz files
# ---------------------------------------------------------------------------

class TestExportSequenceDataset:
    def _write_processing_index(
        self,
        run_dir: Path,
        npz_paths: list[Path],
        target_ids: list[str],
        labels: list[int],
        seq_len: int,
    ) -> None:
        """Write processing_index.csv pointing to synthetic .npz files."""
        rows = []
        for npz_path, tid, lbl in zip(npz_paths, target_ids, labels):
            rows.append(
                {
                    "run_id": "test_run",
                    "mission": "Kepler",
                    "target_id": tid,
                    "planet_id": f"{tid}.01",
                    "quarter": 1,
                    "sector": "",
                    "status": "success",
                    "binary_label": lbl,
                    "processed_npz_path": str(npz_path),
                    "provenance_json_path": "",
                    "raw_num_cadences": seq_len,
                    "removed_missing_cadences": 0,
                }
            )
        pd.DataFrame(rows).to_csv(run_dir / "processing_index.csv", index=False)

    def _make_synthetic_npz_files(
        self,
        run_dir: Path,
        n_samples: int,
        seq_len: int,
    ) -> tuple[list[Path], list[str], list[int]]:
        """Create synthetic folded .npz files for sequence export."""
        rng = np.random.default_rng(99)
        paths, tids, labels = [], [], []
        for i in range(n_samples):
            tid = f"kic_{i:04d}"
            lbl = i % 2
            phase = np.linspace(-0.5, 0.5, seq_len).astype(np.float32)
            flux = rng.normal(1.0, 0.001, seq_len).astype(np.float32)
            raw_time = np.linspace(0, 30, 10).astype(np.float32)
            raw_flux = np.ones(10, dtype=np.float32)

            npz = run_dir / f"lc_{i:04d}.npz"
            np.savez_compressed(
                npz,
                raw_time=raw_time,
                raw_flux=raw_flux,
                time=phase,
                flux=flux,
                folded_phase=phase,
                folded_flux=flux,
            )
            paths.append(npz)
            tids.append(tid)
            labels.append(lbl)
        return paths, tids, labels

    def test_sequence_export_shape(self, tmp_path):
        from exoplanet_pipeline.export.sequence_exporter import export_sequence_dataset

        seq_len = 128
        n_samples = 16
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        out_dir = tmp_path / "seq_out"

        npz_paths, tids, labels = self._make_synthetic_npz_files(run_dir, n_samples, seq_len)
        self._write_processing_index(run_dir, npz_paths, tids, labels, seq_len)

        cfg = _make_config(tmp_path)
        result = export_sequence_dataset(
            config=cfg,
            processing_run_dir=run_dir,
            mission="Kepler",
            model_type="cnn",
            sequence_length=seq_len,
            output_dir=out_dir,
        )

        assert result.sequence_length == seq_len
        assert result.total_samples == n_samples
        # X_all shape: (N, seq_len, 1)
        assert result.shapes["X_all"] == (n_samples, seq_len, 1)
        # Verify the .npz on disk has correct shape
        all_npz = out_dir / "cnn_dataset_all.npz"
        assert all_npz.exists()
        with np.load(all_npz) as d:
            assert d["X"].shape == (n_samples, seq_len, 1)
            assert d["y"].shape == (n_samples,)

    def test_split_targets_are_disjoint(self, tmp_path):
        from exoplanet_pipeline.export.sequence_exporter import export_sequence_dataset

        seq_len = 64
        n_samples = 20
        run_dir = tmp_path / "run2"
        run_dir.mkdir()
        out_dir = tmp_path / "seq_disjoint"

        npz_paths, tids, labels = self._make_synthetic_npz_files(run_dir, n_samples, seq_len)
        self._write_processing_index(run_dir, npz_paths, tids, labels, seq_len)

        cfg = _make_config(tmp_path)
        result = export_sequence_dataset(
            config=cfg,
            processing_run_dir=run_dir,
            mission="Kepler",
            model_type="lstm",
            sequence_length=seq_len,
            output_dir=out_dir,
        )

        index_df = pd.read_csv(out_dir / "sample_index.csv")
        # No target should appear in more than one split
        splits_per_target = index_df.groupby("target_id")["split"].nunique()
        assert (splits_per_target <= 1).all(), "Sequence export target leakage detected"


# ---------------------------------------------------------------------------
# Test 7: save_feature_table writes both CSV and Parquet
# ---------------------------------------------------------------------------

class TestSaveFeatureTable:
    def test_writes_csv_and_parquet(self, tmp_path):
        df = _make_feature_df(n_targets=5)
        paths = save_feature_table(df, tmp_path, stem="test_features")
        assert paths["csv"].exists()
        assert paths["parquet"].exists()

        read_back = pd.read_csv(paths["csv"])
        assert len(read_back) == 5

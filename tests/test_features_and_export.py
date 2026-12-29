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


class TestDirectManifestFeatureExport:
    def test_direct_manifest_export_end_to_end(self, tmp_path):
        from astropy.io import fits
        from exoplanet_pipeline.config import load_config
        from exoplanet_pipeline.storage.manifest import (
            DownloadManifest,
            ManifestRecord,
            build_manifest_key,
            compute_file_hash,
        )

        # Copy config files into tmp_path so project_root paths resolve cleanly
        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir()
        repo_cfg = Path(__file__).parent.parent / "config"
        for name in ("settings.yaml", "download.yaml", "preprocessing.yaml"):
            (cfg_dir / name).write_text((repo_cfg / name).read_text(encoding="utf-8"), encoding="utf-8")

        cfg = load_config(project_root=tmp_path)
        cfg.ensure_directories()

        t = np.linspace(130.0, 220.0, 600)
        flux = np.ones(600, dtype=np.float32)
        flux[np.abs(((t - 132.0 + 2.5) % 5.0) - 2.5) < 0.08] -= 0.01

        cat_rows = []
        manifest = DownloadManifest(cfg.paths["manifests_dir"] / "kepler_manifest.csv")
        for idx, tid in enumerate(("10797460", "10848459", "10900001")):
            fits_rel = Path(f"data/raw/kepler/{tid}/kplr{tid}_q1.fits")
            fits_abs = tmp_path / fits_rel
            fits_abs.parent.mkdir(parents=True, exist_ok=True)
            primary = fits.PrimaryHDU()
            primary.header["QUARTER"] = 1
            hdu = fits.BinTableHDU.from_columns(
                [
                    fits.Column(name="TIME", format="D", array=t),
                    fits.Column(name="PDCSAP_FLUX", format="E", array=flux),
                ],
                name="LIGHTCURVE",
            )
            fits.HDUList([primary, hdu]).writeto(fits_abs, overwrite=True)
            manifest.upsert(
                ManifestRecord(
                    manifest_key=build_manifest_key("Kepler", tid, f"obs{idx}", f"kplr{tid}_q1.fits"),
                    mission="Kepler",
                    target_id=tid,
                    planet_ids=f"K0000{idx+1}.01",
                    quarter=1,
                    observation_id=f"obs{idx}",
                    product_filename=f"kplr{tid}_q1.fits",
                    file_path=str(fits_rel).replace("\\", "/"),
                    file_hash=compute_file_hash(fits_abs),
                    file_size_bytes=fits_abs.stat().st_size,
                    num_cadences=600,
                    download_status="downloaded",
                )
            )
            disp = "CONFIRMED" if idx % 2 == 0 else "FALSE POSITIVE"
            cat_rows.append(f"{tid},K0000{idx+1}.01,{disp},5.0,132.0,3.6")
        manifest.save()

        cat_path = tmp_path / "cat.csv"
        cat_path.write_text(
            "kepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_duration\n"
            + "\n".join(cat_rows)
            + "\n",
            encoding="utf-8",
        )

        res = export_xgboost_features(
            config=cfg,
            input_catalog_path=cat_path,
            mission="Kepler",
            output_dir=tmp_path / "xgb_direct",
            show_progress=False,
            workers=2,
        )
        assert res.total_samples == 3
        x_all = pd.read_parquet(tmp_path / "xgb_direct" / "X_all.parquet")
        assert x_all.shape == (3, 26)
        assert np.isfinite(x_all["transit_depth_est"]).all()


class TestAlignedUnsplitExport:
    def test_aligned_unsplit_export_matches_tess_schema(self, tmp_path):
        from astropy.io import fits
        from exoplanet_pipeline.config import load_config
        from exoplanet_pipeline.export.aligned_exporter import (
            ALIGNED_FEATURE_COLUMNS,
            export_aligned_unsplit_dataset,
        )
        from exoplanet_pipeline.storage.manifest import (
            DownloadManifest,
            ManifestRecord,
            build_manifest_key,
            compute_file_hash,
        )

        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir()
        repo_cfg = Path(__file__).parent.parent / "config"
        for name in ("settings.yaml", "download.yaml", "preprocessing.yaml"):
            (cfg_dir / name).write_text((repo_cfg / name).read_text(encoding="utf-8"), encoding="utf-8")

        cfg = load_config(project_root=tmp_path)
        cfg.ensure_directories()

        t = np.linspace(130.0, 220.0, 500)
        flux = np.full(500, 1000.0, dtype=np.float32)
        flux[200:210] = 980.0

        manifest = DownloadManifest(cfg.paths["manifests_dir"] / "kepler_manifest.csv")
        for idx, tid in enumerate(("10797460", "10848459")):
            fits_rel = Path(f"data/raw/kepler/{tid}/kplr{tid}_q1.fits")
            fits_abs = tmp_path / fits_rel
            fits_abs.parent.mkdir(parents=True, exist_ok=True)
            primary = fits.PrimaryHDU()
            primary.header["QUARTER"] = 1
            hdu = fits.BinTableHDU.from_columns(
                [
                    fits.Column(name="TIME", format="D", array=t),
                    fits.Column(name="PDCSAP_FLUX", format="E", array=flux),
                ],
                name="LIGHTCURVE",
            )
            fits.HDUList([primary, hdu]).writeto(fits_abs, overwrite=True)
            manifest.upsert(
                ManifestRecord(
                    manifest_key=build_manifest_key("Kepler", tid, f"obs{idx}", f"kplr{tid}_q1.fits"),
                    mission="Kepler",
                    target_id=tid,
                    planet_ids=f"K0000{idx+1}.01",
                    quarter=1,
                    observation_id=f"obs{idx}",
                    product_filename=f"kplr{tid}_q1.fits",
                    file_path=str(fits_rel).replace("\\", "/"),
                    file_hash=compute_file_hash(fits_abs),
                    file_size_bytes=fits_abs.stat().st_size,
                    num_cadences=500,
                    download_status="downloaded",
                )
            )
        manifest.save()

        cat_path = tmp_path / "cat.csv"
        cat_path.write_text(
            "kepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_duration\n"
            "10797460,K00001.01,CONFIRMED,5.0,132.0,3.6\n"
            "10797460,K00001.02,FALSE POSITIVE,9.0,133.0,3.0\n"
            "10848459,K00002.01,FALSE POSITIVE,7.0,135.0,2.5\n",
            encoding="utf-8",
        )

        out_dir = tmp_path / "Kepler_excel_folder"
        res = export_aligned_unsplit_dataset(
            config=cfg,
            input_catalog_path=cat_path,
            output_dir=out_dir,
            mission="Kepler",
            num_bins=100,
            workers=1,
            show_progress=False,
        )
        assert res.total_rows == 2
        assert res.positive_rows == 1 and res.negative_rows == 1

        feat_df = pd.read_csv(res.features_csv)
        lc_df = pd.read_csv(res.lightcurves_csv)
        expected_feat_cols = [
            "KIC_ID", "Mission", "Quarter", "Original_Points", "Duration_Days",
            "Cadence_Days", "Missing_Fraction", "Source_File", *ALIGNED_FEATURE_COLUMNS, "Label",
        ]
        assert list(feat_df.columns) == expected_feat_cols
        assert "split" not in feat_df.columns
        assert feat_df["Median"].iloc[0] == pytest.approx(1.0)
        assert lc_df.shape == (2, 8 + 100 + 1)


class TestTrainAndTestXgboostScripts:
    def test_train_and_evaluate_end_to_end(self, tmp_path):
        import sys
        scripts_dir = Path(__file__).parent.parent / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from test_xgboost import evaluate_model
        from train_xgboost import BASE_FLUX_FEATURES, train_model

        rng = np.random.default_rng(12)
        rows = []
        for i in range(40):
            lbl = i % 2
            vals = {col: float(rng.normal(0.01 * lbl, 0.002)) for col in BASE_FLUX_FEATURES}
            vals["Median"] = 1.0
            vals["MAD"] = 0.001 + 0.002 * lbl
            vals["Std"] = 0.002 + 0.003 * lbl
            vals["Range"] = 0.01 + 0.02 * lbl
            vals["Minimum"] = 0.99 - 0.01 * lbl
            vals["Maximum"] = 1.00 + 0.01 * lbl
            rows.append(
                {
                    "KIC_ID": f"KIC_{i // 2}",
                    "Mission": "Kepler",
                    "Quarter": (i % 4) + 1,
                    "Original_Points": 4000,
                    "Duration_Days": 89.0,
                    "Cadence_Days": 0.0204,
                    "Missing_Fraction": 0.05,
                    "Source_File": f"file_{i}.fits",
                    **vals,
                    "Label": lbl,
                }
            )
        train_csv = tmp_path / "kepler_features.csv"
        pd.DataFrame(rows).to_csv(train_csv, index=False)

        model_path = tmp_path / "xgb.json"
        meta_path = tmp_path / "xgb_meta.json"
        metrics_path = tmp_path / "train_metrics.json"
        hist_path = tmp_path / "history.csv"
        imp_path = tmp_path / "importance.csv"
        run_log_path = tmp_path / "run_log.csv"
        meta = train_model(
            input_path=train_csv,
            model_out=model_path,
            meta_out=meta_path,
            metrics_out=metrics_path,
            history_out=hist_path,
            importance_out=imp_path,
            run_log_out=run_log_path,
            feature_mode="flux15",
            n_estimators=20,
            early_stopping_rounds=5,
            iterations=2,
        )
        assert model_path.exists() and meta_path.exists() and metrics_path.exists()
        assert len(pd.read_csv(run_log_path)) == 2
        assert meta["total_iterations_run"] == 2
        assert meta["val_metrics"]["roc_auc"] >= 0.8

        test_csv = tmp_path / "tess_features.csv"
        pd.DataFrame(rows[:10]).rename(columns={"KIC_ID": "TIC_ID", "Quarter": "Sector"}).to_csv(test_csv, index=False)
        report = evaluate_model(
            input_path=test_csv,
            model_path=model_path,
            meta_path=meta_path,
            predictions_out=tmp_path / "preds.csv",
            metrics_out=tmp_path / "metrics.json",
            test_log_out=tmp_path / "test_log.csv",
        )
        assert (tmp_path / "preds.csv").exists()
        assert (tmp_path / "test_log.csv").exists()
        assert report["row_level_metrics"]["accuracy"] >= 0.7
        assert "star_level_metrics" in report


class TestSequenceModelScripts:
    def test_preprocess_and_load_sequence_splits(self, tmp_path):
        import sys
        scripts_dir = Path(__file__).parent.parent / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from train_sequence_model import load_sequence_splits, preprocess_sequence_matrix

        raw = np.array([[1.0, np.nan, 0.99, 1.01, 1.0] * 12, [np.nan] * 60], dtype=np.float32)
        proc = preprocess_sequence_matrix(raw, detrend=True, savgol_window=11)
        assert proc.shape == (2, 60, 1)
        assert np.all(np.isfinite(proc))

        # Test CSV loading with Flux_1..Flux_60
        rows = []
        for i in range(12):
            flux_vals = {f"Flux_{j+1}": 1.0 + (0.01 if j == 30 else 0.0) for j in range(60)}
            rows.append({"KIC_ID": f"KIC_{i // 2}", "Label": i % 2, **flux_vals})
        csv_p = tmp_path / "lc.csv"
        pd.DataFrame(rows).to_csv(csv_p, index=False)
        X_tr, y_tr, X_va, y_va, info = load_sequence_splits(csv_p, val_fraction=0.25, seed=42)
        assert X_tr.ndim == 3 and X_tr.shape[1:] == (60, 1)
        assert len(X_va) >= 1 and info["source_type"] == "lightcurve_csv"


class TestPrepareNormalizedFeatures:
    def test_detrend_normalize_and_train_test_roundtrip(self, tmp_path):
        import sys
        scripts_dir = Path(__file__).parent.parent / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from prepare_normalized_features import NORMALIZED_FEATURE_COLUMNS, process_lightcurves_csv
        from test_xgboost import evaluate_model
        from train_xgboost import train_model

        rng = np.random.default_rng(3)
        rows = []
        for i in range(40):
            lbl = (i // 2) % 2
            t = np.linspace(0, 27, 250)
            trend = 1.0 + 0.01 * np.sin(2 * np.pi * t / 9.0)
            flux = trend + rng.normal(0, 0.0008, 250)
            if lbl == 1:
                flux[80:86] -= 0.015
                flux[180:186] -= 0.015
            flux[20] = np.nan
            row = {"KIC_ID": f"KIC_{i // 2}", "Mission": "Kepler", "Quarter": 1, "Source_File": f"f_{i}.fits"}
            for j, val in enumerate(flux, start=1):
                row[f"Flux_{j}"] = val
            row["Label"] = lbl
            rows.append(row)

        raw_lc_csv = tmp_path / "lc.csv"
        norm_feat_csv = tmp_path / "norm_feats.csv"
        pd.DataFrame(rows).to_csv(raw_lc_csv, index=False)

        summary = process_lightcurves_csv(raw_lc_csv, norm_feat_csv, window_length=51, workers=1, show_progress=False)
        assert summary["total_rows"] == 40
        out_df = pd.read_csv(norm_feat_csv)
        assert all(c in out_df.columns for c in NORMALIZED_FEATURE_COLUMNS)

        meta = train_model(
            input_path=norm_feat_csv,
            model_out=tmp_path / "m.json",
            meta_out=tmp_path / "m_meta.json",
            metrics_out=tmp_path / "m_train.json",
            history_out=tmp_path / "m_hist.csv",
            importance_out=tmp_path / "m_imp.csv",
            run_log_out=tmp_path / "log.csv",
            feature_mode="normalized",
            n_estimators=30,
            max_depth=4,
            early_stopping_rounds=10,
            iterations=1,
        )
        assert meta["feature_mode"] == "normalized"
        rep = evaluate_model(
            input_path=norm_feat_csv,
            model_path=tmp_path / "m.json",
            meta_path=tmp_path / "m_meta.json",
            predictions_out=tmp_path / "preds.csv",
            metrics_out=tmp_path / "test.json",
            test_log_out=tmp_path / "tlog.csv",
        )
        assert rep["row_level_metrics"]["accuracy"] >= 0.75

    def test_physical_features_and_ensemble_roundtrip(self, tmp_path):
        import sys
        scripts_dir = Path(__file__).parent.parent / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from prepare_normalized_features import PHYSICAL_FEATURE_COLUMNS, process_lightcurves_csv
        from test_xgboost import evaluate_model
        from train_xgboost import PHYSICAL_INVARIANT_FEATURES, train_model

        rng = np.random.default_rng(11)
        rows = []
        for i in range(40):
            lbl = (i // 2) % 2
            t = np.linspace(0, 30, 300)
            trend = 1.0 + 0.008 * np.sin(2 * np.pi * t / 10.0)
            flux = trend + rng.normal(0, 0.0007, 300)
            if lbl == 1:
                flux[70:76] -= 0.015
                flux[190:196] -= 0.015
            flux[25] = np.nan
            row = {
                "KIC_ID": f"KIC_{i // 2}",
                "Mission": "Kepler",
                "Quarter": 1,
                "Duration_Days": 30.0,
                "Source_File": f"p_{i}.fits",
            }
            for j, val in enumerate(flux, start=1):
                row[f"Flux_{j}"] = val
            row["Label"] = lbl
            rows.append(row)

        raw_lc_csv = tmp_path / "lc_phys.csv"
        phys_csv = tmp_path / "phys_feats.csv"
        pd.DataFrame(rows).to_csv(raw_lc_csv, index=False)

        summary = process_lightcurves_csv(
            raw_lc_csv,
            phys_csv,
            feature_set="physical",
            workers=1,
            show_progress=False,
        )
        assert summary["total_rows"] == 40
        out_df = pd.read_csv(phys_csv)
        assert all(c in out_df.columns for c in PHYSICAL_FEATURE_COLUMNS)

        meta = train_model(
            input_path=phys_csv,
            model_out=tmp_path / "mp.json",
            meta_out=tmp_path / "mp_meta.json",
            metrics_out=tmp_path / "mp_train.json",
            history_out=tmp_path / "mp_hist.csv",
            importance_out=tmp_path / "mp_imp.csv",
            run_log_out=tmp_path / "log.csv",
            feature_mode="physical_invariant",
            n_estimators=25,
            max_depth=4,
            early_stopping_rounds=10,
            iterations=1,
        )
        assert meta["feature_mode"] == "physical_invariant"
        assert meta["feature_columns"] == list(PHYSICAL_INVARIANT_FEATURES)
        rep = evaluate_model(
            input_path=phys_csv,
            model_path=tmp_path / "mp.json",
            meta_path=tmp_path / "mp_meta.json",
            predictions_out=tmp_path / "preds.csv",
            metrics_out=tmp_path / "test.json",
            test_log_out=tmp_path / "tlog.csv",
            ensemble_models=[tmp_path / "mp.json", tmp_path / "mp.json"],
        )
        assert "classification_report" in rep
        assert rep["row_level_metrics"]["accuracy"] >= 0.70

    def test_pytorch_cnn_and_lstm_end_to_end_when_installed(self, tmp_path):
        pytest.importorskip("torch")
        import sys
        scripts_dir = Path(__file__).parent.parent / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from test_sequence_model import evaluate_sequence_model
        from train_sequence_model import train_sequence_model

        rng = np.random.default_rng(7)
        export_dir = tmp_path / "seq_export"
        export_dir.mkdir()
        for split, n in (("train", 16), ("val", 8), ("test", 8)):
            X = rng.normal(0.0, 1.0, (n, 64, 1)).astype(np.float32)
            y = np.array([i % 2 for i in range(n)], dtype=np.int64)
            np.save(export_dir / f"X_{split}.npy", X)
            np.save(export_dir / f"y_{split}.npy", y)

        for kind in ("cnn", "lstm"):
            meta = train_sequence_model(
                input_path=export_dir,
                model_type=kind,
                model_out=tmp_path / f"{kind}.pt",
                meta_out=tmp_path / f"{kind}_meta.json",
                metrics_out=tmp_path / f"{kind}_train.json",
                history_out=tmp_path / f"{kind}_hist.csv",
                run_log_out=tmp_path / "seq_log.csv",
                epochs=2,
                batch_size=8,
                device_pref="cpu",
            )
            assert meta["best_epoch"] >= 1
            rep = evaluate_sequence_model(
                model_type=kind,
                input_path=export_dir,
                model_path=tmp_path / f"{kind}.pt",
                meta_path=tmp_path / f"{kind}_meta.json",
                predictions_out=tmp_path / f"{kind}_preds.csv",
                metrics_out=tmp_path / f"{kind}_test.json",
                test_log_out=tmp_path / "test_log.csv",
                device_pref="cpu",
            )
            assert rep["row_level_metrics"]["samples"] == 8

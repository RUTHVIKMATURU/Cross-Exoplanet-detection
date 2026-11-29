"""Tests for configuration loading, validation, and run snapshots."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from exoplanet_pipeline.config import (
    ConfigValidationError,
    DetrendingConfig,
    NormalizationConfig,
    SplittingConfig,
    StorageConfig,
    load_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_load_default_configs() -> None:
    cfg = load_config(project_root=PROJECT_ROOT)

    assert cfg.settings.project.name == "exoplanet-pipeline"
    assert cfg.settings.project.default_mission == "Kepler"
    assert cfg.download.get_mission("kepler").cadence == "long"
    assert cfg.download.get_mission("TESS").author == "SPOC"
    assert cfg.download.storage.overwrite_raw is False
    assert cfg.preprocessing.detrending.method == "savgol"
    assert cfg.preprocessing.resampling.sequence_length == 1024


def test_paths_and_ensure_directories(tmp_path: Path) -> None:
    # Copy config files into tmp_path so we don't mutate repo directories during test
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    for name in ("settings.yaml", "download.yaml", "preprocessing.yaml"):
        (cfg_dir / name).write_text((PROJECT_ROOT / "config" / name).read_text(encoding="utf-8"), encoding="utf-8")

    cfg = load_config(project_root=tmp_path)
    cfg.ensure_directories()

    assert (tmp_path / "data" / "raw" / "kepler").is_dir()
    assert (tmp_path / "data" / "raw" / "tess").is_dir()
    assert (tmp_path / "data" / "processed" / "kepler").is_dir()
    assert (tmp_path / "data" / "processed" / "tess").is_dir()
    assert (tmp_path / "data" / "manifests").is_dir()
    assert (tmp_path / "logs").is_dir()


def test_save_snapshot_writes_reproducible_config(tmp_path: Path) -> None:
    cfg = load_config(project_root=PROJECT_ROOT)
    run_id = cfg.generate_run_id(prefix="test")
    snapshot_path = cfg.save_snapshot(output_dir=tmp_path, run_id=run_id)

    assert snapshot_path.exists()
    loaded = yaml.safe_load(snapshot_path.read_text(encoding="utf-8"))
    assert loaded["run_id"] == run_id
    assert loaded["preprocessing"]["version"] == cfg.preprocessing.version
    assert loaded["settings"]["splitting"]["random_seed"] == 42


def test_config_validation_errors() -> None:
    with pytest.raises(ConfigValidationError, match="sum to 1.0"):
        SplittingConfig(train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)

    with pytest.raises(ConfigValidationError, match="odd integer"):
        DetrendingConfig(window_length=400)

    with pytest.raises(ConfigValidationError, match="polyorder"):
        DetrendingConfig(window_length=5, polyorder=5)

    with pytest.raises(ConfigValidationError, match="normalization.method"):
        NormalizationConfig(method="minmax")

    with pytest.raises(ConfigValidationError, match="preserve_raw"):
        StorageConfig(preserve_raw=False)


def test_unknown_mission_raises() -> None:
    cfg = load_config(project_root=PROJECT_ROOT)
    with pytest.raises(ConfigValidationError, match="not configured"):
        cfg.download.get_mission("CoRoT")

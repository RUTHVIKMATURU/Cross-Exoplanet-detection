"""Configuration loading, validation, path resolution, and run-snapshot utilities."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


class ConfigValidationError(ValueError):
    """Raised when configuration values are invalid or inconsistent."""


def _load_yaml_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigValidationError(f"Expected mapping at root of {path}, got {type(data).__name__}")
    return data


@dataclass(frozen=True)
class ProjectInfoConfig:
    name: str = "exoplanet-pipeline"
    version: str = "0.1.0"
    default_mission: str = "Kepler"


@dataclass(frozen=True)
class PathsConfig:
    raw_dir: str = "data/raw"
    interim_dir: str = "data/interim"
    processed_dir: str = "data/processed"
    features_dir: str = "data/features"
    metadata_dir: str = "data/metadata"
    manifests_dir: str = "data/manifests"
    logs_dir: str = "logs"

    def resolve(self, project_root: Path) -> dict[str, Path]:
        return {
            "raw_dir": project_root / self.raw_dir,
            "interim_dir": project_root / self.interim_dir,
            "processed_dir": project_root / self.processed_dir,
            "features_dir": project_root / self.features_dir,
            "metadata_dir": project_root / self.metadata_dir,
            "manifests_dir": project_root / self.manifests_dir,
            "logs_dir": project_root / self.logs_dir,
        }


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    console_level: str = "INFO"
    file_level: str = "DEBUG"
    log_file: str = "pipeline.log"
    max_bytes: int = 10_485_760
    backup_count: int = 5

    def __post_init__(self) -> None:
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        for field_name in ("level", "console_level", "file_level"):
            val = getattr(self, field_name).upper()
            if val not in valid_levels:
                raise ConfigValidationError(f"Invalid logging.{field_name}: {val}")
        if self.max_bytes <= 0:
            raise ConfigValidationError("logging.max_bytes must be positive")
        if self.backup_count < 0:
            raise ConfigValidationError("logging.backup_count must be >= 0")


@dataclass(frozen=True)
class LabelMappingConfig:
    positive_labels: tuple[str, ...] = ("CONFIRMED", "CP", "KP", "1")
    negative_labels: tuple[str, ...] = ("FALSE POSITIVE", "FP", "0")
    uncertain_labels: tuple[str, ...] = ("CANDIDATE", "PC", "APC")
    include_uncertain: bool = False


@dataclass(frozen=True)
class DatasetConfig:
    comment_char: str = "#"
    column_mapping: dict[str, list[str]] = field(default_factory=dict)
    label_mapping: LabelMappingConfig = field(default_factory=LabelMappingConfig)


@dataclass(frozen=True)
class SplittingConfig:
    strategy: str = "group_by_target"
    group_column: str = "target_id"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    stratify: bool = True
    source_mission: str = "Kepler"
    target_mission: str = "TESS"

    def __post_init__(self) -> None:
        ratios = (self.train_ratio, self.val_ratio, self.test_ratio)
        if any(r < 0.0 or r > 1.0 for r in ratios):
            raise ConfigValidationError("Split ratios must be in [0.0, 1.0]")
        if abs(sum(ratios) - 1.0) > 1e-6:
            raise ConfigValidationError(
                f"Split ratios must sum to 1.0, got {sum(ratios):.6f}"
            )
        if self.strategy not in {"group_by_target"}:
            raise ConfigValidationError(
                f"Unsupported splitting strategy '{self.strategy}'. Must be 'group_by_target'."
            )


@dataclass(frozen=True)
class SettingsConfig:
    project: ProjectInfoConfig
    paths: PathsConfig
    logging: LoggingConfig
    dataset: DatasetConfig
    splitting: SplittingConfig


@dataclass(frozen=True)
class MissionDownloadConfig:
    author: str = "Kepler"
    cadence: str = "long"
    exptime: float | int | None = None
    quarters: list[int] | None = None
    sectors: list[int] | None = None
    flux_column: str = "pdcsap_flux"

    def __post_init__(self) -> None:
        if self.cadence not in {"long", "short", "fast", "any"}:
            raise ConfigValidationError(f"Invalid cadence '{self.cadence}'")


@dataclass(frozen=True)
class NetworkConfig:
    max_retries: int = 4
    backoff_base_seconds: float = 2.0
    backoff_max_seconds: float = 60.0
    timeout_seconds: int = 60
    rate_limit_delay_seconds: float = 0.25

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ConfigValidationError("network.max_retries must be >= 0")
        if self.backoff_base_seconds <= 0:
            raise ConfigValidationError("network.backoff_base_seconds must be > 0")
        if self.backoff_max_seconds < self.backoff_base_seconds:
            raise ConfigValidationError("network.backoff_max_seconds must be >= backoff_base_seconds")
        if self.timeout_seconds <= 0:
            raise ConfigValidationError("network.timeout_seconds must be > 0")


@dataclass(frozen=True)
class StorageConfig:
    preserve_raw: bool = True
    overwrite_raw: bool = False
    verify_fits: bool = True
    hash_algorithm: str = "sha256"
    skip_existing_valid: bool = True
    download_dir_per_target: bool = True

    def __post_init__(self) -> None:
        if self.hash_algorithm not in {"sha256", "md5"}:
            raise ConfigValidationError(f"Unsupported hash_algorithm: {self.hash_algorithm}")
        if not self.preserve_raw:
            raise ConfigValidationError("storage.preserve_raw must remain True to protect raw FITS files")


@dataclass(frozen=True)
class DownloadConfig:
    missions: dict[str, MissionDownloadConfig]
    network: NetworkConfig
    storage: StorageConfig

    def get_mission(self, mission: str) -> MissionDownloadConfig:
        for key, cfg in self.missions.items():
            if key.lower() == mission.lower():
                return cfg
        raise ConfigValidationError(f"Mission '{mission}' is not configured in download.yaml")


@dataclass(frozen=True)
class QualityFilterConfig:
    enabled: bool = True
    kepler_bitmask: str | int = "default"
    tess_bitmask: str | int = "default"


@dataclass(frozen=True)
class MissingValuesConfig:
    enabled: bool = True
    drop_nan_time: bool = True
    drop_nan_flux: bool = True
    drop_inf: bool = True
    drop_nonpositive_flux: bool = False


@dataclass(frozen=True)
class OutlierRemovalConfig:
    enabled: bool = True
    method: str = "sigma_clip"
    sigma_upper: float | None = 4.0
    sigma_lower: float | None = None
    max_iters: int = 3

    def __post_init__(self) -> None:
        if self.method not in {"sigma_clip", "mad"}:
            raise ConfigValidationError(f"Invalid outlier_removal.method: {self.method}")
        if self.max_iters < 1:
            raise ConfigValidationError("outlier_removal.max_iters must be >= 1")


@dataclass(frozen=True)
class DetrendingConfig:
    enabled: bool = True
    method: str = "savgol"
    window_length: int = 401
    polyorder: int = 2
    break_tolerance: int = 5
    niters: int = 3
    sigma: float = 3.0
    mask_transits: bool = True

    def __post_init__(self) -> None:
        if self.method not in {"savgol", "lightkurve_flatten"}:
            raise ConfigValidationError(f"Invalid detrending.method: {self.method}")
        if self.window_length < 3 or self.window_length % 2 == 0:
            raise ConfigValidationError("detrending.window_length must be an odd integer >= 3")
        if self.polyorder < 0 or self.polyorder >= self.window_length:
            raise ConfigValidationError("detrending.polyorder must satisfy 0 <= polyorder < window_length")


@dataclass(frozen=True)
class NormalizationConfig:
    enabled: bool = True
    method: str = "median"
    center_at_zero: bool = False

    def __post_init__(self) -> None:
        if self.method not in {"median", "robust", "standard"}:
            raise ConfigValidationError(f"Invalid normalization.method: {self.method}")


@dataclass(frozen=True)
class PhaseFoldingConfig:
    enabled: bool = False
    normalize_phase: bool = True
    phase_range: tuple[float, float] = (-0.5, 0.5)
    require_ephemeris: bool = True

    def __post_init__(self) -> None:
        if len(self.phase_range) != 2 or self.phase_range[0] >= self.phase_range[1]:
            raise ConfigValidationError("phase_folding.phase_range must be a [low, high] pair with low < high")


@dataclass(frozen=True)
class ResamplingConfig:
    enabled: bool = False
    method: str = "bin"
    sequence_length: int = 1024
    guard_full_quarter_downsample: bool = True

    def __post_init__(self) -> None:
        if self.method not in {"bin", "interpolate"}:
            raise ConfigValidationError(f"Invalid resampling.method: {self.method}")
        if self.sequence_length < 16:
            raise ConfigValidationError("resampling.sequence_length must be >= 16")


@dataclass(frozen=True)
class ExportConfig:
    cnn_sequence_length: int = 1024
    lstm_sequence_length: int = 1024
    xgboost_formats: tuple[str, ...] = ("csv", "parquet")

    def __post_init__(self) -> None:
        if self.cnn_sequence_length < 16 or self.lstm_sequence_length < 16:
            raise ConfigValidationError("Export sequence lengths must be >= 16")


@dataclass(frozen=True)
class PreprocessingConfig:
    version: str
    preserve_raw_arrays: bool
    quality_filter: QualityFilterConfig
    missing_values: MissingValuesConfig
    outlier_removal: OutlierRemovalConfig
    detrending: DetrendingConfig
    normalization: NormalizationConfig
    phase_folding: PhaseFoldingConfig
    resampling: ResamplingConfig
    export: ExportConfig


@dataclass(frozen=True)
class PipelineConfig:
    project_root: Path
    settings: SettingsConfig
    download: DownloadConfig
    preprocessing: PreprocessingConfig

    @property
    def paths(self) -> dict[str, Path]:
        return self.settings.paths.resolve(self.project_root)

    def get_mission_raw_dir(self, mission: str) -> Path:
        return self.paths["raw_dir"] / mission.lower()

    def get_mission_processed_dir(self, mission: str) -> Path:
        return self.paths["processed_dir"] / mission.lower()

    def ensure_directories(self) -> None:
        for path in self.paths.values():
            path.mkdir(parents=True, exist_ok=True)
        for mission in ("kepler", "tess"):
            (self.paths["raw_dir"] / mission).mkdir(parents=True, exist_ok=True)
            (self.paths["processed_dir"] / mission).mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_root": str(self.project_root),
            "settings": asdict(self.settings),
            "download": asdict(self.download),
            "preprocessing": asdict(self.preprocessing),
        }

    def config_hash(self) -> str:
        payload = json.dumps(
            {
                "settings": asdict(self.settings),
                "download": asdict(self.download),
                "preprocessing": asdict(self.preprocessing),
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]

    def generate_run_id(self, prefix: str = "run") -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return f"{prefix}_{timestamp}_{self.config_hash()}"

    def save_snapshot(self, output_dir: Path | None = None, run_id: str | None = None) -> Path:
        target_dir = output_dir or (self.paths["metadata_dir"] / "runs")
        target_dir.mkdir(parents=True, exist_ok=True)
        effective_run_id = run_id or self.generate_run_id()
        snapshot_path = target_dir / f"{effective_run_id}_config.yaml"
        payload = self.to_dict()
        payload["run_id"] = effective_run_id
        payload["saved_at_utc"] = datetime.now(timezone.utc).isoformat()
        with snapshot_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, sort_keys=False)
        return snapshot_path


def _parse_settings(raw: dict[str, Any]) -> SettingsConfig:
    project_raw = raw.get("project", {})
    paths_raw = raw.get("paths", {})
    logging_raw = raw.get("logging", {})
    dataset_raw = raw.get("dataset", {})
    label_raw = dataset_raw.get("label_mapping", {})
    splitting_raw = raw.get("splitting", {})

    label_mapping = LabelMappingConfig(
        positive_labels=tuple(label_raw.get("positive_labels", ("CONFIRMED", "CP", "KP", "1"))),
        negative_labels=tuple(label_raw.get("negative_labels", ("FALSE POSITIVE", "FP", "0"))),
        uncertain_labels=tuple(label_raw.get("uncertain_labels", ("CANDIDATE", "PC", "APC"))),
        include_uncertain=bool(label_raw.get("include_uncertain", False)),
    )

    return SettingsConfig(
        project=ProjectInfoConfig(**project_raw),
        paths=PathsConfig(**paths_raw),
        logging=LoggingConfig(**logging_raw),
        dataset=DatasetConfig(
            comment_char=dataset_raw.get("comment_char", "#"),
            column_mapping=dataset_raw.get("column_mapping", {}),
            label_mapping=label_mapping,
        ),
        splitting=SplittingConfig(**splitting_raw),
    )


def _parse_download(raw: dict[str, Any]) -> DownloadConfig:
    missions_raw = raw.get("missions", {})
    missions = {
        name: MissionDownloadConfig(**cfg)
        for name, cfg in missions_raw.items()
    }
    return DownloadConfig(
        missions=missions,
        network=NetworkConfig(**raw.get("network", {})),
        storage=StorageConfig(**raw.get("storage", {})),
    )


def _parse_preprocessing(raw: dict[str, Any]) -> PreprocessingConfig:
    phase_raw = dict(raw.get("phase_folding", {}))
    if "phase_range" in phase_raw:
        phase_raw["phase_range"] = tuple(phase_raw["phase_range"])

    export_raw = dict(raw.get("export", {}))
    if "xgboost_formats" in export_raw:
        export_raw["xgboost_formats"] = tuple(export_raw["xgboost_formats"])

    return PreprocessingConfig(
        version=str(raw.get("version", "1.0.0")),
        preserve_raw_arrays=bool(raw.get("preserve_raw_arrays", True)),
        quality_filter=QualityFilterConfig(**raw.get("quality_filter", {})),
        missing_values=MissingValuesConfig(**raw.get("missing_values", {})),
        outlier_removal=OutlierRemovalConfig(**raw.get("outlier_removal", {})),
        detrending=DetrendingConfig(**raw.get("detrending", {})),
        normalization=NormalizationConfig(**raw.get("normalization", {})),
        phase_folding=PhaseFoldingConfig(**phase_raw),
        resampling=ResamplingConfig(**raw.get("resampling", {})),
        export=ExportConfig(**export_raw),
    )


def discover_project_root(start_dir: Path | None = None) -> Path:
    """Walk upward from start_dir (or CWD) to find directory containing config/settings.yaml."""
    current = (start_dir or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "config" / "settings.yaml").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate project root containing 'config/settings.yaml'. "
        "Pass project_root or config_dir explicitly."
    )


def load_config(
    project_root: str | Path | None = None,
    config_dir: str | Path | None = None,
    settings_path: str | Path | None = None,
    download_path: str | Path | None = None,
    preprocessing_path: str | Path | None = None,
) -> PipelineConfig:
    """Load and validate all YAML configuration files into a PipelineConfig object."""
    root = Path(project_root).resolve() if project_root else discover_project_root()
    cfg_dir = Path(config_dir).resolve() if config_dir else (root / "config")

    settings_file = Path(settings_path) if settings_path else (cfg_dir / "settings.yaml")
    download_file = Path(download_path) if download_path else (cfg_dir / "download.yaml")
    preproc_file = Path(preprocessing_path) if preprocessing_path else (cfg_dir / "preprocessing.yaml")

    settings = _parse_settings(_load_yaml_file(settings_file))
    download = _parse_download(_load_yaml_file(download_file))
    preprocessing = _parse_preprocessing(_load_yaml_file(preproc_file))

    return PipelineConfig(
        project_root=root,
        settings=settings,
        download=download,
        preprocessing=preprocessing,
    )


def main() -> None:
    """CLI entrypoint to validate configuration files and print resolved settings."""
    cfg = load_config()
    cfg.ensure_directories()
    run_id = cfg.generate_run_id(prefix="verify")
    print(f"Configuration loaded successfully (run_id={run_id})")
    print(f"Project root: {cfg.project_root}")
    print(f"Default mission: {cfg.settings.project.default_mission}")
    print(f"Preprocessing version: {cfg.preprocessing.version}")


if __name__ == "__main__":
    main()

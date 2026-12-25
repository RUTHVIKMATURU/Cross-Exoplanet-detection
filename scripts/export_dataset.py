"""CLI script to export model-ready datasets for 1D-CNN, LSTM, and XGBoost."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from exoplanet_pipeline.config import load_config
from exoplanet_pipeline.export.feature_exporter import export_xgboost_features
from exoplanet_pipeline.export.sequence_exporter import export_sequence_dataset
from exoplanet_pipeline.logging_config import setup_logging
from exoplanet_pipeline.validation.quality_report import _find_latest_processing_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export target-split datasets for 1D-CNN, LSTM, and XGBoost."
    )
    parser.add_argument("--mission", default="Kepler", help="Mission name (Kepler or TESS).")
    parser.add_argument(
        "--model",
        required=True,
        choices=["cnn", "lstm", "xgboost", "all"],
        help="Target model format to export.",
    )
    parser.add_argument(
        "--processing-run",
        default=None,
        help="Preprocessing run directory (defaults to latest run under data/processed/<mission>/).",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Optional catalog CSV to extract XGBoost features directly from raw FITS in memory.",
    )
    parser.add_argument("--sequence-length", type=int, default=None, help="Override sequence length for CNN/LSTM.")
    parser.add_argument("--output-dir", default=None, help="Output directory override.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override for target-grouped splits.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes for feature extraction (default: 8).")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parents[1]
    cfg = load_config(project_root=project_root)
    cfg.ensure_directories()
    setup_logging(cfg.settings.logging, log_dir=cfg.paths["logs_dir"])

    if args.seed is not None:
        cfg = replace(
            cfg,
            settings=replace(
                cfg.settings,
                splitting=replace(cfg.settings.splitting, random_seed=args.seed),
            ),
        )

    proc_dir: Path | None = None
    if not (args.model == "xgboost" and args.input and not args.processing_run):
        proc_dir = (
            Path(args.processing_run)
            if args.processing_run
            else _find_latest_processing_run(cfg.get_mission_processed_dir(args.mission))
        )
        if proc_dir is None:
            raise FileNotFoundError(
                f"No preprocessing runs found for mission '{args.mission}'. Run scripts/preprocess.py first."
            )

    models = ["cnn", "lstm", "xgboost"] if args.model == "all" else [args.model]
    outputs: dict[str, dict] = {}

    for m in models:
        target_out = (Path(args.output_dir) / m) if (args.output_dir and len(models) > 1) else args.output_dir
        if m in {"cnn", "lstm"}:
            assert proc_dir is not None
            res = export_sequence_dataset(
                config=cfg,
                processing_run_dir=proc_dir,
                mission=args.mission,
                model_type=m,
                sequence_length=args.sequence_length,
                output_dir=target_out,
            )
            outputs[m] = {
                "run_id": res.run_id,
                "total_samples": res.total_samples,
                "shapes": {k: list(v) for k, v in res.shapes.items()},
                "output_dir": str(res.output_dir),
            }
        else:
            res_xgb = export_xgboost_features(
                config=cfg,
                processing_run_dir=proc_dir,
                input_catalog_path=args.input if proc_dir is None else None,
                mission=args.mission,
                output_dir=target_out,
                show_progress=not args.no_progress,
                workers=args.workers,
            )
            outputs[m] = {
                "run_id": res_xgb.run_id,
                "total_samples": res_xgb.total_samples,
                "num_features": len(res_xgb.feature_columns),
                "output_dir": str(res_xgb.output_dir),
            }

    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()

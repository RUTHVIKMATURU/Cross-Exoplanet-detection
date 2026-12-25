"""CLI script to extract light-curve numerical features into CSV and Parquet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exoplanet_pipeline.config import load_config
from exoplanet_pipeline.features.feature_extractor import (
    FEATURE_COLUMNS,
    extract_features_from_processing_run,
    save_feature_table,
)
from exoplanet_pipeline.logging_config import setup_logging
from exoplanet_pipeline.validation.quality_report import _find_latest_processing_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate numerical light-curve feature tables (CSV & Parquet) for tabular ML."
    )
    parser.add_argument("--mission", default="Kepler", help="Mission name (Kepler or TESS).")
    parser.add_argument(
        "--processing-run",
        default=None,
        help="Preprocessing run directory (defaults to latest run under data/processed/<mission>/).",
    )
    parser.add_argument("--output-dir", default=None, help="Output directory override (defaults to data/features/).")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes (default: 8).")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parents[1]
    cfg = load_config(project_root=project_root)
    cfg.ensure_directories()
    setup_logging(cfg.settings.logging, log_dir=cfg.paths["logs_dir"])

    proc_dir = (
        Path(args.processing_run)
        if args.processing_run
        else _find_latest_processing_run(cfg.get_mission_processed_dir(args.mission))
    )
    if proc_dir is None:
        raise FileNotFoundError(
            f"No preprocessing runs found for mission '{args.mission}'. Run scripts/preprocess.py first."
        )

    df = extract_features_from_processing_run(
        config=cfg,
        processing_run_dir=proc_dir,
        show_progress=not args.no_progress,
        workers=args.workers,
    )
    run_id = cfg.generate_run_id(prefix=f"feat_{args.mission.lower()}")
    out_dir = Path(args.output_dir) if args.output_dir else (cfg.paths["features_dir"] / f"{args.mission.lower()}_{run_id}")
    saved = save_feature_table(df, out_dir, stem=f"{args.mission.lower()}_features")

    summary = {
        "run_id": run_id,
        "mission": args.mission,
        "num_rows": len(df),
        "num_features": len(FEATURE_COLUMNS),
        "csv_path": str(saved["csv"]),
        "parquet_path": str(saved["parquet"]),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

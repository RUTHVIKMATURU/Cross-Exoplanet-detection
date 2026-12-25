"""CLI script to preprocess raw FITS light curves using YAML configuration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exoplanet_pipeline.config import load_config
from exoplanet_pipeline.logging_config import setup_logging
from exoplanet_pipeline.preprocessing.pipeline import run_preprocessing_batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run configurable preprocessing on downloaded raw light curves."
    )
    parser.add_argument("--mission", default="Kepler", help="Mission name (Kepler or TESS).")
    parser.add_argument(
        "--input",
        default=None,
        help="Optional catalog CSV/Excel providing planet ephemerides for transit masking and phase folding.",
    )
    parser.add_argument("--manifest", default=None, help="Optional manifest CSV path override.")
    parser.add_argument("--config", default=None, help="Optional preprocessing.yaml path override.")
    parser.add_argument("--target-id", nargs="+", default=None, help="Optional specific KIC/TIC target IDs.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of targets to preprocess.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes (default: 8).")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parents[1]
    cfg = load_config(project_root=project_root, preprocessing_path=args.config)
    cfg.ensure_directories()
    setup_logging(cfg.settings.logging, log_dir=cfg.paths["logs_dir"])

    summary = run_preprocessing_batch(
        config=cfg,
        mission=args.mission,
        input_catalog_path=args.input,
        manifest_path=args.manifest,
        target_ids=args.target_id,
        limit=args.limit,
        show_progress=not args.no_progress,
        workers=args.workers,
    )
    print(json.dumps(summary.to_dict(), indent=2))


if __name__ == "__main__":
    main()

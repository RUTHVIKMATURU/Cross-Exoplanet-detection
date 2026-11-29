"""CLI script to validate raw/processed datasets and generate CSV reports and plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from exoplanet_pipeline.config import load_config
from exoplanet_pipeline.logging_config import setup_logging
from exoplanet_pipeline.validation.quality_report import generate_quality_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate downloaded/preprocessed light curves and generate quality reports + plots."
    )
    parser.add_argument("--mission", default="Kepler", help="Mission name (Kepler or TESS).")
    parser.add_argument("--input", default=None, help="Optional input CSV/Excel catalog for class & mapping metrics.")
    parser.add_argument("--manifest", default=None, help="Optional download manifest CSV override.")
    parser.add_argument("--processing-run", default=None, help="Optional preprocessing run directory override.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory for reports & plots.")
    parser.add_argument("--verify-fits", action="store_true", help="Re-open and verify every FITS file on disk.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG diagnostic plots.")
    parser.add_argument("--max-lc-plots", type=int, default=3, help="Max sample light-curve comparison plots.")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if validation errors are found.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parents[1]
    cfg = load_config(project_root=project_root)
    cfg.ensure_directories()
    setup_logging(cfg.settings.logging, log_dir=cfg.paths["logs_dir"])

    report = generate_quality_report(
        config=cfg,
        mission=args.mission,
        input_catalog_path=args.input,
        manifest_path=args.manifest,
        processing_run_dir=args.processing_run,
        output_dir=args.output_dir,
        verify_fits=args.verify_fits,
        generate_plots=not args.no_plots,
        max_lc_plots=args.max_lc_plots,
    )
    print(json.dumps(report.summary, indent=2))
    print(f"Reports saved to: {report.report_dir}")

    if args.strict and not report.validation.passed:
        sys.exit(1)


if __name__ == "__main__":
    main()

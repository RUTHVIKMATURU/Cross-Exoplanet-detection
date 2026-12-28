"""CLI script to export unsplit Kepler CSV tables aligned with Tess_excel_folder/."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from exoplanet_pipeline.config import load_config
from exoplanet_pipeline.export.aligned_exporter import export_aligned_unsplit_dataset
from exoplanet_pipeline.logging_config import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export unsplit aligned <mission>_features.csv and <mission>_lightcurves.csv."
    )
    parser.add_argument("--mission", default="Kepler", help="Mission name (Kepler or TESS).")
    parser.add_argument("--input", default="data/interim/kepler_full_labeled.csv", help="Catalog CSV.")
    parser.add_argument(
        "--output-dir",
        default="Kepler_excel_folder",
        help="Destination folder (defaults to Kepler_excel_folder).",
    )
    parser.add_argument("--num-bins", type=int, default=2000, help="Uniform time bins (default: 2000).")
    parser.add_argument("--workers", type=int, default=10, help="Parallel worker processes.")
    parser.add_argument("--limit", type=int, default=None, help="Optional target limit for quick testing.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parents[1]
    cfg = load_config(project_root=project_root)
    cfg.ensure_directories()
    setup_logging(cfg.settings.logging, log_dir=cfg.paths["logs_dir"])

    res = export_aligned_unsplit_dataset(
        config=cfg,
        input_catalog_path=args.input,
        output_dir=args.output_dir,
        mission=args.mission,
        num_bins=args.num_bins,
        workers=args.workers,
        limit=args.limit,
        show_progress=not args.no_progress,
    )
    payload = asdict(res)
    payload["features_csv"] = str(res.features_csv)
    payload["lightcurves_csv"] = str(res.lightcurves_csv)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

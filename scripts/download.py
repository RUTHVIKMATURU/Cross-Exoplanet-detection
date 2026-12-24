"""CLI script to ingest a planet catalog and download raw light curves from NASA MAST."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exoplanet_pipeline.acquisition.download_manager import DownloadManager
from exoplanet_pipeline.config import load_config
from exoplanet_pipeline.logging_config import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download raw Kepler or TESS light curves from NASA MAST with manifest tracking."
    )
    parser.add_argument("--input", required=True, help="Path to input CSV/TSV/Excel catalog.")
    parser.add_argument("--mission", default="Kepler", help="Mission name (Kepler or TESS).")
    parser.add_argument("--target-id", nargs="+", default=None, help="Optional specific KIC/TIC target IDs.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of unique targets to process.")
    parser.add_argument("--cadence", default=None, choices=["long", "short", "fast", "any"], help="Cadence override.")
    parser.add_argument("--quarters", nargs="+", type=int, default=None, help="Specific Kepler quarters.")
    parser.add_argument("--sectors", nargs="+", type=int, default=None, help="Specific TESS sectors.")
    parser.add_argument("--force", action="store_true", help="Re-download and overwrite existing raw FITS files.")
    parser.add_argument("--retry-failed", action="store_true", help="Only process previously failed targets.")
    parser.add_argument("--dry-run", action="store_true", help="Plan downloads without fetching or writing FITS.")
    parser.add_argument("--include-uncertain", action="store_true", help="Include CANDIDATE records.")
    parser.add_argument(
        "--archive-fallback",
        action="store_true",
        help="Query NASA Exoplanet Archive when KIC/TIC ID is missing.",
    )
    parser.add_argument("--workers", type=int, default=6, help="Concurrent download workers (default: 6).")
    parser.add_argument(
        "--refresh-search",
        action="store_true",
        help="Re-query MAST even for targets already marked complete in metadata.",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parents[1]
    cfg = load_config(project_root=project_root)
    cfg.ensure_directories()
    setup_logging(cfg.settings.logging, log_dir=cfg.paths["logs_dir"])

    manager = DownloadManager(config=cfg)
    summary = manager.run(
        mission=args.mission,
        input_path=args.input,
        target_ids=args.target_id,
        force=args.force,
        retry_failed=args.retry_failed,
        dry_run=args.dry_run,
        limit=args.limit,
        include_uncertain=True if args.include_uncertain else None,
        use_archive_fallback=args.archive_fallback,
        cadence=args.cadence,
        quarters=args.quarters,
        sectors=args.sectors,
        show_progress=not args.no_progress,
        workers=args.workers,
        fast_skip_completed=not args.refresh_search,
    )
    print(json.dumps(summary.to_dict(), indent=2))


if __name__ == "__main__":
    main()

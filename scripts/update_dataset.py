"""CLI script for incremental dataset updates, failure retries, and integrity verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exoplanet_pipeline.acquisition.download_manager import DownloadManager
from exoplanet_pipeline.config import load_config
from exoplanet_pipeline.logging_config import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Incrementally update raw light-curve datasets without re-downloading valid files."
    )
    parser.add_argument("--mission", default="Kepler", help="Mission name (Kepler or TESS).")
    parser.add_argument("--input", default=None, help="Optional updated CSV/TSV/Excel catalog.")
    parser.add_argument("--target-id", nargs="+", default=None, help="Specific KIC/TIC target ID(s) to update.")
    parser.add_argument("--force", action="store_true", help="Force re-download and overwrite existing raw FITS.")
    parser.add_argument("--retry-failed", action="store_true", help="Retry only failed or corrupted targets.")
    parser.add_argument("--dry-run", action="store_true", help="Preview missing/failed items without downloading.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of targets to process.")
    parser.add_argument("--include-uncertain", action="store_true", help="Include CANDIDATE records when --input set.")
    parser.add_argument(
        "--archive-fallback",
        action="store_true",
        help="Query NASA Exoplanet Archive when KIC/TIC ID is missing.",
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
        show_progress=not args.no_progress,
    )
    print(json.dumps(summary.to_dict(), indent=2))


if __name__ == "__main__":
    main()

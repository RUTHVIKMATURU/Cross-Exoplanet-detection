"""Tests for structured console and rotating file logging."""

from __future__ import annotations

import logging
from pathlib import Path

from exoplanet_pipeline.config import LoggingConfig
from exoplanet_pipeline.logging_config import get_logger, setup_logging


def test_setup_logging_creates_file_and_avoids_duplicates(tmp_path: Path) -> None:
    cfg = LoggingConfig(level="DEBUG", console_level="INFO", file_level="DEBUG", log_file="test_run.log")

    logger1 = setup_logging(config=cfg, log_dir=tmp_path, run_id="run_001")
    logger2 = setup_logging(config=cfg, log_dir=tmp_path, run_id="run_002")

    assert logger1 is logger2
    assert len(logger2.handlers) == 2

    child = get_logger("tests.sample")
    child.info("Phase 1 logging verification message")

    for handler in logger2.handlers:
        handler.flush()

    log_file = tmp_path / "test_run.log"
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "[run_002]" in content
    assert "Phase 1 logging verification message" in content

    # Clean up file handlers so tmp_path can be removed cleanly on Windows
    for handler in list(logger2.handlers):
        handler.close()
        logger2.removeHandler(handler)
    assert isinstance(logging.getLogger("exoplanet_pipeline").handlers, list)

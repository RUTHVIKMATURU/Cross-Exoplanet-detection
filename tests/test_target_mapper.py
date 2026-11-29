"""Offline unit tests for target identifier validation and authoritative mapping."""

from __future__ import annotations

import pandas as pd

from exoplanet_pipeline.acquisition.target_mapper import (
    LocalCatalogResolver,
    parse_star_id,
    resolve_targets,
)


def test_parse_star_id_rejects_koi_and_planet_names() -> None:
    assert parse_star_id("10797460", "KIC") == ("10797460", "ok")
    assert parse_star_id("KIC 10797460", "KIC") == ("10797460", "ok")
    assert parse_star_id(10797460.0, "KIC") == ("10797460", "ok")

    # Never treat KOI or planet name or wrong mission prefix as KIC ID
    pid, reason = parse_star_id("K00752.01", "KIC")
    assert pid is None
    assert "rejected_koi_like_value" in reason

    pid2, reason2 = parse_star_id("Kepler-227 b", "KIC")
    assert pid2 is None
    assert "non_numeric_identifier" in reason2

    pid3, reason3 = parse_star_id("TIC 123456", "KIC")
    assert pid3 is None
    assert "wrong_mission_prefix" in reason3


def test_resolve_targets_preserves_unresolved_and_uses_fallback_resolver() -> None:
    df = pd.DataFrame(
        {
            "planet_id": ["Kepler-227 b", "K00753.01", "Unknown-1 b", "Bad-Row"],
            "koi_id": ["K00752.01", "K00753.01", "K99999.01", "K00888.01"],
            "kic_id": ["10797460", None, None, "K00888.01"],
        }
    )

    resolver = LocalCatalogResolver({"K00753.01": "10811496"})
    resolved = resolve_targets(df, mission="Kepler", resolver=resolver)

    assert len(resolved) == 4  # Never silently drops records
    assert resolved.loc[0, "target_id"] == "10797460"
    assert resolved.loc[0, "mapping_status"] == "direct"

    assert resolved.loc[1, "target_id"] == "10811496"
    assert resolved.loc[1, "mapping_status"] == "resolved_local"

    assert pd.isna(resolved.loc[2, "target_id"])
    assert resolved.loc[2, "mapping_status"] == "unresolved"

    assert pd.isna(resolved.loc[3, "target_id"])
    assert resolved.loc[3, "mapping_status"] == "invalid_identifier"

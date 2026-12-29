"""Evaluate a trained XGBoost exoplanet classifier and persist test metrics."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

# Allow direct execution: python scripts/test_xgboost.py
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sklearn.metrics import classification_report

from train_xgboost import (  # noqa: E402
    add_precomputed_interactions,
    build_feature_matrix,
    compute_metrics,
    get_probabilities,
)


def resolve_threshold(threshold_arg: str, meta: dict[str, Any]) -> float:
    """Resolve 'auto_acc', 'auto_f1', or explicit numeric probability threshold."""
    raw = str(threshold_arg).strip().lower()
    if raw == "auto_acc":
        return float(meta.get("best_accuracy_threshold", 0.5))
    if raw in {"auto", "auto_f1"}:
        return float(meta.get("best_f1_threshold", 0.5))
    threshold = float(raw)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")
    return threshold


def resolve_default_input_path(meta: dict[str, Any]) -> Path:
    """Infer matching test source from training metadata when --input is omitted."""
    trained_src = Path(str(meta.get("input_path", "")))
    if trained_src.is_dir() and (trained_src / "X_test.parquet").exists():
        return trained_src
    fmode = str(meta.get("feature_mode", "")).lower()
    if fmode.startswith("physical"):
        tess_phys = Path("Tess_excel_folder/tess_physical_features.csv")
        if tess_phys.exists():
            return tess_phys
    if fmode == "normalized":
        tess_norm = Path("Tess_excel_folder/tess_normalized_features.csv")
        if tess_norm.exists():
            return tess_norm
    tess_csv = Path("Tess_excel_folder/tess_features.csv")
    if tess_csv.exists():
        return tess_csv
    raise FileNotFoundError("Could not infer default test input; pass --input explicitly.")


def load_test_data(
    input_path: Path,
    feature_mode: str,
    expected_cols: list[str],
    include_interactions: bool = True,
) -> tuple[pd.DataFrame, np.ndarray | None, pd.DataFrame]:
    """Load test features, optional labels, and identifier metadata from a split directory or CSV."""
    if input_path.is_dir():
        x_path = input_path / "X_test.parquet"
        y_path = input_path / "y_test.parquet"
        if not x_path.exists():
            raise FileNotFoundError(x_path)

        X = pd.read_parquet(x_path).astype(float)
        if include_interactions or any(c not in X.columns for c in expected_cols):
            X = add_precomputed_interactions(X)

        missing = [c for c in expected_cols if c not in X.columns]
        if missing:
            raise ValueError(f"Missing model features in {x_path}: {missing}")
        X = X[expected_cols].astype(float)

        pred_df = pd.DataFrame(index=X.index)
        y_true = None
        if y_path.exists():
            y_df = pd.read_parquet(y_path)
            if "binary_label" in y_df.columns:
                y_true = y_df["binary_label"].to_numpy(dtype=np.int64)
                pred_df = y_df.copy()

        split_path = input_path / "split_assignments.csv"
        if split_path.exists():
            sa = pd.read_csv(split_path)
            te_sa = sa[sa["split"] == "test"].reset_index(drop=True)
            if len(te_sa) == len(X):
                cols = [c for c in ("target_id", "planet_id", "quarter", "binary_label") if c in te_sa.columns]
                pred_df = te_sa[cols].copy()
                if y_true is None and "binary_label" in pred_df.columns:
                    y_true = pred_df["binary_label"].to_numpy(dtype=np.int64)

        return X, y_true, pred_df

    df = pd.read_csv(input_path)
    X, _ = build_feature_matrix(df, feature_mode=feature_mode)
    missing = [c for c in expected_cols if c not in X.columns]
    if missing:
        raise ValueError(
            f"CSV '{input_path}' is missing expected model features {missing}. "
            "Pass --input matching the model's training feature set."
        )
    X = X[expected_cols].astype(float)

    y_true = None
    if "Label" in df.columns and df["Label"].isin([0, 1]).all():
        y_true = df["Label"].to_numpy(dtype=np.int64)

    metadata_cols = ["TIC_ID", "KIC_ID", "target_id", "Mission", "Sector", "Quarter", "Source_File", "Label"]
    available_cols = [c for c in metadata_cols if c in df.columns]
    pred_df = df[available_cols].copy()
    return X, y_true, pred_df


def evaluate_model(
    input_path: str | Path | None = None,
    model_path: str | Path = "models/xgboost_kepler.json",
    meta_path: str | Path = "models/xgboost_kepler_meta.json",
    predictions_out: str | Path = "models/test_predictions.csv",
    metrics_out: str | Path = "models/test_metrics.json",
    test_log_out: str | Path = "models/testing_metrics_log.csv",
    threshold: str | float = "auto_acc",
    ensemble_models: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Load trained XGBoost Booster(s) + metadata, score test data, and persist metrics & predictions."""
    model_p = Path(model_path)
    meta_p = Path(meta_path)
    if not model_p.exists():
        raise FileNotFoundError(model_p)
    if not meta_p.exists():
        raise FileNotFoundError(meta_p)

    with meta_p.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    feature_mode = str(meta.get("feature_mode", "flux15"))
    expected_cols = meta.get("feature_columns")
    if not expected_cols:
        raise ValueError("Training metadata does not contain feature_columns.")
    include_interactions = bool(meta.get("include_interactions", False))
    eff_threshold = resolve_threshold(str(threshold), meta)

    resolved_input = Path(input_path) if input_path is not None else resolve_default_input_path(meta)

    model_paths: list[Path]
    if ensemble_models:
        model_paths = [Path(p) for p in ensemble_models]
    elif meta.get("ensemble_model_paths"):
        model_paths = [Path(p) for p in meta["ensemble_model_paths"]]
    else:
        model_paths = [model_p]

    boosters: list[xgb.Booster] = []
    for mp in model_paths:
        if not mp.exists():
            raise FileNotFoundError(mp)
        b = xgb.Booster()
        b.load_model(mp)
        if b.feature_names is not None and list(b.feature_names) != list(expected_cols):
            raise ValueError(f"Model feature names in {mp} do not match training metadata.")
        boosters.append(b)

    X, y_true, pred_df = load_test_data(
        input_path=resolved_input,
        feature_mode=feature_mode,
        expected_cols=list(expected_cols),
        include_interactions=include_interactions,
    )
    if len(X) == 0:
        raise ValueError("Test dataset is empty.")
    if y_true is not None and len(y_true) != len(X):
        raise ValueError("Number of labels does not match test samples.")

    probs = np.mean([get_probabilities(b, X) for b in boosters], axis=0)
    preds = (probs >= eff_threshold).astype(int)

    pred_df = pred_df.reset_index(drop=True)
    pred_df["pred_prob"] = probs
    pred_df["pred_label"] = preds

    pred_p = Path(predictions_out)
    pred_p.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(pred_p, index=False)

    report: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(resolved_input),
        "model_path": str(model_p),
        "feature_mode": feature_mode,
        "include_interactions": include_interactions,
        "num_features": len(expected_cols),
        "num_samples": len(X),
        "threshold_used": eff_threshold,
        "predictions_path": str(pred_p),
        "positive_predictions": int(preds.sum()),
        "negative_predictions": int(len(preds) - preds.sum()),
        "model_best_rounds": meta.get("best_total_rounds"),
        "selected_training_iteration": meta.get("selected_best_iteration"),
        "resumed_from": meta.get("resumed_from"),
    }

    if y_true is not None:
        row_m = compute_metrics(y_true, probs, threshold=eff_threshold)
        report["row_level_metrics"] = row_m
        report["classification_report"] = classification_report(
            y_true, preds, target_names=["Non-Planet (0)", "Planet (1)"], output_dict=True, zero_division=0
        )
        if abs(eff_threshold - 0.5) > 1e-6:
            report["row_level_metrics_at_0_5"] = compute_metrics(y_true, probs, threshold=0.5)

        star_col = next((c for c in ("TIC_ID", "KIC_ID", "target_id") if c in pred_df.columns), None)
        label_col = next((c for c in ("Label", "binary_label") if c in pred_df.columns), None)
        if star_col and label_col:
            star_agg = pred_df.groupby(star_col, sort=False).agg(
                true_label=(label_col, "max"),
                mean_prob=("pred_prob", "mean"),
            )
            report["star_level_metrics"] = compute_metrics(
                star_agg["true_label"].to_numpy(dtype=int),
                star_agg["mean_prob"].to_numpy(dtype=float),
                threshold=eff_threshold,
            )
            report["num_unique_stars"] = int(len(star_agg))

        log_p = Path(test_log_out)
        log_p.parent.mkdir(parents=True, exist_ok=True)
        star_m = report.get("star_level_metrics", {})
        log_row = pd.DataFrame(
            [
                {
                    "evaluated_at_utc": report["evaluated_at_utc"],
                    "input_path": str(resolved_input),
                    "feature_mode": feature_mode,
                    "threshold_used": eff_threshold,
                    "row_roc_auc": row_m["roc_auc"],
                    "row_accuracy": row_m["accuracy"],
                    "row_f1": row_m["f1"],
                    "star_roc_auc": star_m.get("roc_auc"),
                    "star_accuracy": star_m.get("accuracy"),
                    "star_f1": star_m.get("f1"),
                }
            ]
        )
        if log_p.exists():
            log_row.to_csv(log_p, mode="a", header=False, index=False)
        else:
            log_row.to_csv(log_p, index=False)
    else:
        report["evaluation_status"] = "No ground-truth labels available. Predictions generated without metrics."

    metrics_p = Path(metrics_out)
    metrics_p.parent.mkdir(parents=True, exist_ok=True)
    with metrics_p.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate trained XGBoost exoplanet classifier.")
    parser.add_argument(
        "--input",
        default=None,
        help="Test directory (e.g., data/features/kepler_full_xgb) or CSV (auto-detected from metadata if omitted).",
    )
    parser.add_argument("--model", default="models/xgboost_kepler.json")
    parser.add_argument("--meta", default="models/xgboost_kepler_meta.json")
    parser.add_argument("--predictions-out", default="models/test_predictions.csv")
    parser.add_argument("--metrics-out", default="models/test_metrics.json")
    parser.add_argument("--test-log-out", default="models/testing_metrics_log.csv")
    parser.add_argument(
        "--threshold",
        default="auto_acc",
        help="auto_acc, auto_f1, or explicit threshold such as 0.5.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = evaluate_model(
        input_path=args.input,
        model_path=args.model,
        meta_path=args.meta,
        predictions_out=args.predictions_out,
        metrics_out=args.metrics_out,
        test_log_out=args.test_log_out,
        threshold=args.threshold,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Evaluate a trained XGBoost model on aligned TESS (or Kepler) features CSV."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import xgboost as xgb

# Allow running directly as `python scripts/test_xgboost.py`
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from train_xgboost import build_feature_matrix, compute_binary_metrics  # noqa: E402


def evaluate_model(
    input_path: str | Path,
    model_path: str | Path,
    meta_path: str | Path,
    predictions_out: str | Path,
    metrics_out: str | Path,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Load trained XGBoost model, score an aligned features CSV, and save predictions + metrics."""
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    feature_mode = str(meta.get("feature_mode", "flux15"))
    expected_cols = list(meta["feature_columns"])

    df = pd.read_csv(input_path)
    X, built_cols = build_feature_matrix(df, feature_mode=feature_mode)
    if built_cols != expected_cols:
        X = X[expected_cols]

    clf = xgb.XGBClassifier()
    clf.load_model(model_path)

    probs = clf.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    pred_df = df[[c for c in ("TIC_ID", "KIC_ID", "Mission", "Sector", "Quarter", "Source_File", "Label") if c in df.columns]].copy()
    pred_df["pred_prob"] = probs
    pred_df["pred_label"] = preds

    pred_path = Path(predictions_out)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(pred_path, index=False)

    report: dict[str, Any] = {
        "input_path": str(input_path),
        "model_path": str(model_path),
        "feature_mode": feature_mode,
        "num_features": len(expected_cols),
        "predictions_path": str(pred_path),
    }

    if "Label" in df.columns and df["Label"].isin([0, 1]).all():
        y_true = df["Label"].to_numpy(dtype=int)
        report["row_level_metrics"] = compute_binary_metrics(y_true, probs, threshold=threshold)

        star_col = "TIC_ID" if "TIC_ID" in pred_df.columns else ("KIC_ID" if "KIC_ID" in pred_df.columns else None)
        if star_col is not None:
            star_agg = pred_df.groupby(star_col, sort=False).agg(
                true_label=("Label", "max"),
                mean_prob=("pred_prob", "mean"),
            )
            report["star_level_metrics"] = compute_binary_metrics(
                star_agg["true_label"].to_numpy(dtype=int),
                star_agg["mean_prob"].to_numpy(dtype=float),
                threshold=threshold,
            )

    metrics_path = Path(metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Test trained XGBoost model on aligned TESS/Kepler features.")
    parser.add_argument(
        "--input",
        default="Tess_excel_folder/tess_features.csv",
        help="Input aligned test CSV (default: Tess_excel_folder/tess_features.csv).",
    )
    parser.add_argument(
        "--model",
        default="models/xgboost_kepler.json",
        help="Path to trained XGBoost model.",
    )
    parser.add_argument(
        "--meta",
        default="models/xgboost_kepler_meta.json",
        help="Path to training metadata JSON.",
    )
    parser.add_argument(
        "--predictions-out",
        default="models/tess_predictions.csv",
        help="Output CSV path for per-row predictions.",
    )
    parser.add_argument(
        "--metrics-out",
        default="models/tess_test_metrics.json",
        help="Output JSON path for evaluation metrics.",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification decision threshold.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = evaluate_model(
        input_path=args.input,
        model_path=args.model,
        meta_path=args.meta,
        predictions_out=args.predictions_out,
        metrics_out=args.metrics_out,
        threshold=args.threshold,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

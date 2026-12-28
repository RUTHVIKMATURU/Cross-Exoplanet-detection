"""Evaluate a trained 1D-CNN or LSTM PyTorch model and save predictions and metrics."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_sequence_model import (  # noqa: E402
    _require_torch,
    build_sequence_model,
    compute_binary_metrics,
    predict_probs,
    preprocess_sequence_matrix,
)


def _resolve_threshold(threshold_arg: str, meta: dict[str, Any]) -> float:
    raw = str(threshold_arg).strip().lower()
    if raw == "auto_acc":
        return float(meta.get("best_accuracy_threshold", 0.5))
    if raw in {"auto", "auto_f1"}:
        return float(meta.get("best_f1_threshold", 0.5))
    val = float(raw)
    if not 0.0 <= val <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")
    return val


def _load_test_sequences(
    input_path: Path,
    expected_seq_len: int,
    detrend_csv: bool,
) -> tuple[np.ndarray, np.ndarray | None, pd.DataFrame]:
    if input_path.is_dir():
        X = np.load(input_path / "X_test.npy").astype(np.float32)
        y = np.load(input_path / "y_test.npy").astype(np.int64) if (input_path / "y_test.npy").exists() else None
        X = preprocess_sequence_matrix(X[:, :, 0], detrend=False)
        pred_df = pd.DataFrame(index=range(len(X)))
        split_csv = input_path / "split_assignments.csv"
        if split_csv.exists():
            sa = pd.read_csv(split_csv)
            te_sa = sa[sa["split"] == "test"].reset_index(drop=True)
            if len(te_sa) == len(X):
                cols = [c for c in ("target_id", "planet_id", "quarter", "binary_label") if c in te_sa.columns]
                pred_df = te_sa[cols].copy()
        return X, y, pred_df

    df = pd.read_csv(input_path)
    flux_cols = [c for c in df.columns if c.startswith("Flux_")]
    if not flux_cols:
        raise KeyError(f"No Flux_* columns found in {input_path}")
    if len(flux_cols) != expected_seq_len:
        raise ValueError(f"Sequence length mismatch: CSV has {len(flux_cols)}, model expects {expected_seq_len}.")

    X = preprocess_sequence_matrix(df[flux_cols].to_numpy(dtype=np.float32), detrend=detrend_csv)
    y = df["Label"].to_numpy(dtype=np.int64) if ("Label" in df.columns and df["Label"].isin([0, 1]).all()) else None
    meta_cols = [c for c in ("TIC_ID", "KIC_ID", "target_id", "Mission", "Sector", "Quarter", "Source_File", "Label") if c in df.columns]
    return X, y, df[meta_cols].copy()


def evaluate_sequence_model(
    model_type: str = "cnn",
    input_path: str | Path | None = None,
    model_path: str | Path | None = None,
    meta_path: str | Path | None = None,
    predictions_out: str | Path | None = None,
    metrics_out: str | Path | None = None,
    test_log_out: str | Path = "models/testing_metrics_log.csv",
    threshold: str | float = "auto_acc",
    batch_size: int = 128,
    device_pref: str = "auto",
) -> dict[str, Any]:
    """Load trained 1D-CNN or LSTM weights, score test sequences, and persist metrics."""
    torch, _, _, _ = _require_torch()
    kind = model_type.strip().lower()

    m_path = Path(model_path or f"models/{kind}_kepler.pt")
    meta_p = Path(meta_path or f"models/{kind}_kepler_meta.json")
    if not m_path.exists():
        raise FileNotFoundError(m_path)
    if not meta_p.exists():
        raise FileNotFoundError(meta_p)

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    seq_len = int(meta["sequence_length"])
    detrend_csv = bool(meta.get("detrend_csv", True))
    eff_threshold = _resolve_threshold(str(threshold), meta)

    if input_path is not None:
        resolved_in = Path(input_path)
    else:
        src = Path(str(meta.get("input_path", "")))
        if src.is_dir() and (src / "X_test.npy").exists():
            resolved_in = src
        else:
            resolved_in = Path("Tess_excel_folder/tess_lightcurves.csv")

    X, y_true, pred_df = _load_test_sequences(resolved_in, expected_seq_len=seq_len, detrend_csv=detrend_csv)

    if device_pref == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_pref)

    model = build_sequence_model(kind, seq_len=seq_len).to(device)
    model.load_state_dict(torch.load(m_path, map_location=device, weights_only=True))

    probs = predict_probs(model, X, batch_size=batch_size, device=device)
    preds = (probs >= eff_threshold).astype(int)

    pred_df = pred_df.reset_index(drop=True)
    pred_df["pred_prob"] = probs
    pred_df["pred_label"] = preds

    pred_p = Path(predictions_out or f"models/{kind}_test_predictions.csv")
    pred_p.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(pred_p, index=False)

    report: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": kind,
        "input_path": str(resolved_in),
        "model_path": str(m_path),
        "sequence_length": seq_len,
        "num_samples": len(X),
        "threshold_used": eff_threshold,
        "predictions_path": str(pred_p),
    }

    if y_true is not None:
        row_m = compute_binary_metrics(y_true, probs, threshold=eff_threshold)
        report["row_level_metrics"] = row_m
        if abs(eff_threshold - 0.5) > 1e-6:
            report["row_level_metrics_at_0_5"] = compute_binary_metrics(y_true, probs, threshold=0.5)

        star_col = next((c for c in ("TIC_ID", "KIC_ID", "target_id") if c in pred_df.columns), None)
        label_col = next((c for c in ("Label", "binary_label") if c in pred_df.columns), None)
        if star_col and label_col:
            star_agg = pred_df.groupby(star_col, sort=False).agg(
                true_label=(label_col, "max"),
                mean_prob=("pred_prob", "mean"),
            )
            report["star_level_metrics"] = compute_binary_metrics(
                star_agg["true_label"].to_numpy(dtype=int),
                star_agg["mean_prob"].to_numpy(dtype=float),
                threshold=eff_threshold,
            )

        log_p = Path(test_log_out)
        log_p.parent.mkdir(parents=True, exist_ok=True)
        star_m = report.get("star_level_metrics", {})
        log_row = pd.DataFrame(
            [
                {
                    "evaluated_at_utc": report["evaluated_at_utc"],
                    "input_path": str(resolved_in),
                    "feature_mode": f"{kind}_{seq_len}",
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

    metrics_p = Path(metrics_out or f"models/{kind}_test_metrics.json")
    metrics_p.parent.mkdir(parents=True, exist_ok=True)
    with metrics_p.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate trained PyTorch 1D-CNN or LSTM classifier.")
    parser.add_argument("--model", required=True, choices=["cnn", "lstm"])
    parser.add_argument("--input", default=None, help="Export directory or lightcurves CSV.")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--meta", default=None)
    parser.add_argument("--predictions-out", default=None)
    parser.add_argument("--metrics-out", default=None)
    parser.add_argument("--test-log-out", default="models/testing_metrics_log.csv")
    parser.add_argument("--threshold", default="auto_acc", help="auto_acc, auto_f1, or float like 0.5.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = evaluate_sequence_model(
        model_type=args.model,
        input_path=args.input,
        model_path=args.model_path,
        meta_path=args.meta,
        predictions_out=args.predictions_out,
        metrics_out=args.metrics_out,
        test_log_out=args.test_log_out,
        threshold=args.threshold,
        batch_size=args.batch_size,
        device_pref=args.device,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

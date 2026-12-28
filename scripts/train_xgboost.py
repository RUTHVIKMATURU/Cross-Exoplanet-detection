"""Train an XGBoost exoplanet classifier on unsplit aligned Kepler features."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

BASE_FLUX_FEATURES: tuple[str, ...] = (
    "Mean",
    "Median",
    "Std",
    "Variance",
    "Minimum",
    "Maximum",
    "Range",
    "Skewness",
    "Kurtosis",
    "Percentile_5",
    "Percentile_25",
    "Percentile_75",
    "Percentile_95",
    "MAD",
    "RMS",
)

RATIO_FEATURES: tuple[str, ...] = (
    "Skewness",
    "Kurtosis",
    "dip_over_mad",
    "peak_over_mad",
    "p5_over_mad",
    "p25_over_mad",
    "iqr_over_mad",
    "range_over_std",
    "dip_to_peak",
    "mean_shift_std",
)


def build_feature_matrix(df: pd.DataFrame, feature_mode: str = "flux15") -> tuple[pd.DataFrame, list[str]]:
    """Construct aligned feature matrix X without target or mission-specific metadata leakage."""
    missing_base = [c for c in BASE_FLUX_FEATURES if c not in df.columns]
    if missing_base:
        raise KeyError(f"Input CSV is missing required aligned flux columns: {missing_base}")

    mode = feature_mode.strip().lower()
    eps = 1e-9

    ratio_df = pd.DataFrame(index=df.index)
    if mode in {"ratios", "both"}:
        ratio_df["Skewness"] = df["Skewness"].astype(float)
        ratio_df["Kurtosis"] = df["Kurtosis"].astype(float)
        ratio_df["dip_over_mad"] = (df["Median"] - df["Minimum"]) / (df["MAD"] + eps)
        ratio_df["peak_over_mad"] = (df["Maximum"] - df["Median"]) / (df["MAD"] + eps)
        ratio_df["p5_over_mad"] = (df["Median"] - df["Percentile_5"]) / (df["MAD"] + eps)
        ratio_df["p25_over_mad"] = (df["Median"] - df["Percentile_25"]) / (df["MAD"] + eps)
        ratio_df["iqr_over_mad"] = (df["Percentile_75"] - df["Percentile_25"]) / (df["MAD"] + eps)
        ratio_df["range_over_std"] = df["Range"] / (df["Std"] + eps)
        ratio_df["dip_to_peak"] = (df["Median"] - df["Minimum"]) / (df["Maximum"] - df["Median"] + eps)
        ratio_df["mean_shift_std"] = (df["Mean"] - df["Median"]) / (df["Std"] + eps)

    if mode == "flux15":
        cols = list(BASE_FLUX_FEATURES)
        X = df[cols].astype(float).copy()
    elif mode == "ratios":
        cols = list(RATIO_FEATURES)
        X = ratio_df[cols].astype(float).copy()
    elif mode == "both":
        flux_part = df[list(BASE_FLUX_FEATURES)].astype(float)
        extra_ratios = [c for c in RATIO_FEATURES if c not in BASE_FLUX_FEATURES]
        X = pd.concat([flux_part, ratio_df[extra_ratios]], axis=1)
        cols = list(X.columns)
    else:
        raise ValueError(f"Unsupported feature_mode '{feature_mode}'. Use flux15, ratios, or both.")

    X = X.replace([np.inf, -np.inf], np.nan)
    return X, cols


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Compute standard binary classification metrics."""
    preds = (probs >= threshold).astype(int)
    unique_classes = np.unique(y_true)
    roc_auc = float(roc_auc_score(y_true, probs)) if len(unique_classes) > 1 else float("nan")
    pr_auc = float(average_precision_score(y_true, probs)) if len(unique_classes) > 1 else float("nan")
    cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()
    return {
        "threshold": float(threshold),
        "samples": int(len(y_true)),
        "positives": int((y_true == 1).sum()),
        "negatives": int((y_true == 0).sum()),
        "roc_auc": round(roc_auc, 4) if np.isfinite(roc_auc) else None,
        "pr_auc": round(pr_auc, 4) if np.isfinite(pr_auc) else None,
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "confusion_matrix_tn_fp_fn_tp": cm,
    }


def train_model(
    input_path: str | Path,
    model_out: str | Path,
    meta_out: str | Path,
    feature_mode: str = "flux15",
    val_fraction: float = 0.15,
    n_estimators: int = 500,
    max_depth: int = 5,
    learning_rate: float = 0.05,
    early_stopping_rounds: int = 40,
    balance_classes: bool = True,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Train XGBClassifier with star-grouped early-stopping validation and save model + metadata."""
    df = pd.read_csv(input_path)
    if "Label" not in df.columns:
        raise KeyError(f"Expected 'Label' column in {input_path}")

    df = df[df["Label"].isin([0, 1])].reset_index(drop=True)
    X, feature_cols = build_feature_matrix(df, feature_mode=feature_mode)
    y = df["Label"].to_numpy(dtype=np.int64)

    group_col = "KIC_ID" if "KIC_ID" in df.columns else ("TIC_ID" if "TIC_ID" in df.columns else None)
    if group_col is not None and df[group_col].nunique() >= 4:
        gss = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        tr_idx, va_idx = next(gss.split(X, y, groups=df[group_col].astype(str)))
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(df))
        cut = max(1, int(round(len(df) * (1.0 - val_fraction))))
        tr_idx, va_idx = perm[:cut], perm[cut:]

    X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
    X_va, y_va = X.iloc[va_idx], y[va_idx]

    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    spw = float(n_neg / n_pos) if (balance_classes and n_pos > 0) else 1.0

    clf = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        tree_method="hist",
        device=device,
        eval_metric="auc",
        early_stopping_rounds=early_stopping_rounds,
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    tr_prob = clf.predict_proba(X_tr)[:, 1]
    va_prob = clf.predict_proba(X_va)[:, 1]

    model_path = Path(model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    clf.save_model(model_path)

    meta = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path),
        "model_path": str(model_path),
        "feature_mode": feature_mode,
        "feature_columns": feature_cols,
        "group_column": group_col,
        "val_fraction": val_fraction,
        "scale_pos_weight": round(spw, 4),
        "best_iteration": int(getattr(clf, "best_iteration", n_estimators)),
        "train_metrics": compute_binary_metrics(y_tr, tr_prob),
        "val_metrics": compute_binary_metrics(y_va, va_prob),
    }

    meta_path = Path(meta_out)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train XGBoost on unsplit aligned Kepler features.")
    parser.add_argument(
        "--input",
        default="Kepler_excel_folder/kepler_features.csv",
        help="Input aligned features CSV (default: Kepler_excel_folder/kepler_features.csv).",
    )
    parser.add_argument(
        "--model-out",
        default="models/xgboost_kepler.json",
        help="Path to save trained XGBoost model.",
    )
    parser.add_argument(
        "--meta-out",
        default="models/xgboost_kepler_meta.json",
        help="Path to save training metadata and feature schema.",
    )
    parser.add_argument(
        "--feature-mode",
        default="flux15",
        choices=["flux15", "ratios", "both"],
        help="Feature set: flux15 (exact 15 shared stats), ratios (dimensionless), or both.",
    )
    parser.add_argument("--val-fraction", type=float, default=0.15, help="Internal star-grouped validation fraction.")
    parser.add_argument("--n-estimators", type=int, default=500, help="Max boosting rounds.")
    parser.add_argument("--max-depth", type=int, default=5, help="Max tree depth.")
    parser.add_argument("--learning-rate", type=float, default=0.05, help="Learning rate.")
    parser.add_argument("--no-balance", action="store_true", help="Disable scale_pos_weight class balancing.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="XGBoost training device.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    meta = train_model(
        input_path=args.input,
        model_out=args.model_out,
        meta_out=args.meta_out,
        feature_mode=args.feature_mode,
        val_fraction=args.val_fraction,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        balance_classes=not args.no_balance,
        device=args.device,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

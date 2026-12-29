"""Train and iteratively improve an XGBoost exoplanet classifier."""

from __future__ import annotations

import argparse
import json
import tempfile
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

BASE_FLUX_FEATURES = (
    "Mean", "Median", "Std", "Variance", "Minimum",
    "Maximum", "Range", "Skewness", "Kurtosis",
    "Percentile_5", "Percentile_25", "Percentile_75",
    "Percentile_95", "MAD", "RMS",
)

RATIO_FEATURES = (
    "Skewness", "Kurtosis", "dip_over_mad",
    "peak_over_mad", "p5_over_mad", "p25_over_mad",
    "iqr_over_mad", "range_over_std",
    "dip_to_peak", "mean_shift_std",
)

NORMALIZED_FEATURES = (
    "z_mean", "z_std", "z_min", "z_max",
    "z_p01", "z_p05", "z_p25", "z_p75", "z_p95", "z_p99",
    "frac_dip_2_5", "frac_dip_4_0", "frac_flare_3_0",
    "tail_asym", "max_box_snr", "dip_clusters",
)

# 59 physical-time detrended, CDPP, BLS-periodogram, and morphology features (prepare_normalized_features.py --feature-set physical)
PHYSICAL_ALL_FEATURES = (
    "dt_hours", "missing_frac", "hf_noise_ppm", "mad_ppm", "red_to_white",
    "fast_to_med_mad", "slow_to_med_mad", "rot_to_hf", "rot_to_med",
    "z_mean_w", "z_std_w", "z_p005", "z_p01_phys", "z_p05_phys",
    "z_p95_phys", "z_p99_phys", "z_p995", "neg_tail_ratio", "neg_extreme_ratio",
    "z_skew", "z_kurt", "neg_top3_conc", "pos_top3_conc", "neg_pos_energy_ratio",
    "cdpp_ratio_2h", "cdpp_ratio_4h", "cdpp_ratio_7h", "cdpp_ratio_11h",
    "best_cdpp_snr", "best_box_depth_mad", "best_box_depth_rel", "best_pos_box_snr",
    "box_dip_flare_asym", "box_sharp_vs_broad", "fast_depth_retain", "best_dur_h",
    "v_shape_ratio", "ingress_egress_asym", "shoulder_asym", "in_vs_out_mad",
    "transit_rate_3_5_per_10d", "transit_rate_5_0_per_10d",
    "depth_consistency", "spacing_regularity", "odd_even_diff",
    "bls_short_snr", "bls_short_period_d", "bls_short_duty",
    "bls_short_prominence", "bls_short_sec_ratio", "bls_full_snr",
    "acf_peak_max", "sinusoid_r2", "fft_comb_ratio",
    "frac_dip_2_5s", "frac_dip_3_5s", "frac_dip_5s", "frac_flare_3s", "dip_to_flare_frac",
)

# Strictly unsupervised low-shift physical features (KS(Kepler, TESS) < 0.28, zero TESS labels used)
PHYSICAL_LOW_KS_FEATURES = (
    "fft_comb_ratio", "sinusoid_r2", "red_to_white", "acf_peak_max", "z_mean_w",
    "neg_extreme_ratio", "z_p95_phys", "neg_tail_ratio", "dip_to_flare_frac", "z_p05_phys",
    "frac_dip_5s", "in_vs_out_mad", "bls_full_snr", "best_dur_h", "box_sharp_vs_broad",
    "depth_consistency", "shoulder_asym", "odd_even_diff", "neg_top3_conc", "z_p01_phys",
    "frac_dip_2_5s", "frac_dip_3_5s", "z_p005", "bls_short_duty", "v_shape_ratio",
    "fast_depth_retain", "transit_rate_5_0_per_10d", "bls_short_sec_ratio",
    "ingress_egress_asym", "best_cdpp_snr", "spacing_regularity",
)

# Strictly unsupervised adversarial mission-discriminator pruned physical features (16 features, zero TESS labels used)
PHYSICAL_INVARIANT_FEATURES = (
    "z_p005", "z_p01_phys", "z_p05_phys", "neg_top3_conc",
    "best_cdpp_snr", "best_dur_h", "ingress_egress_asym", "shoulder_asym",
    "depth_consistency", "odd_even_diff", "bls_short_duty", "bls_short_sec_ratio",
    "acf_peak_max", "sinusoid_r2", "frac_dip_2_5s", "frac_dip_3_5s",
)

PHYSICAL_INVARIANT_ALT_FEATURES = (
    "z_p95_phys", "box_sharp_vs_broad", "fast_depth_retain", "best_dur_h",
    "v_shape_ratio", "ingress_egress_asym", "shoulder_asym", "transit_rate_5_0_per_10d",
    "depth_consistency", "spacing_regularity", "odd_even_diff", "bls_short_duty",
    "bls_short_sec_ratio", "acf_peak_max", "sinusoid_r2", "dip_to_flare_frac",
)

# Multi-iteration hyperparameter schedule ordered from balanced baseline to regularized shallow/medium tuning
ITERATION_PROFILES: tuple[dict[str, Any], ...] = (
    {"max_depth": 6, "learning_rate": 0.05, "min_child_weight": 1, "subsample": 0.80, "colsample_bytree": 0.80, "reg_alpha": 0.0, "reg_lambda": 1.0, "gamma": 0.0},
    {"max_depth": 8, "learning_rate": 0.04, "min_child_weight": 5, "subsample": 0.85, "colsample_bytree": 0.80, "reg_alpha": 0.5, "reg_lambda": 2.0, "gamma": 0.1},
    {"max_depth": 9, "learning_rate": 0.03, "min_child_weight": 8, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 1.0, "reg_lambda": 4.0, "gamma": 0.15},
    {"max_depth": 10, "learning_rate": 0.025, "min_child_weight": 12, "subsample": 0.90, "colsample_bytree": 0.80, "reg_alpha": 1.5, "reg_lambda": 6.0, "gamma": 0.2},
    {"max_depth": 7, "learning_rate": 0.02, "min_child_weight": 6, "subsample": 0.85, "colsample_bytree": 0.75, "reg_alpha": 2.0, "reg_lambda": 8.0, "gamma": 0.1},
)

CROSS_MISSION_PROFILES: tuple[dict[str, Any], ...] = (
    {"max_depth": 5, "learning_rate": 0.025, "min_child_weight": 30, "subsample": 0.80, "colsample_bytree": 0.75, "reg_alpha": 3.0, "reg_lambda": 20.0, "gamma": 0.4},
    {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 30, "subsample": 0.80, "colsample_bytree": 0.75, "reg_alpha": 5.0, "reg_lambda": 25.0, "gamma": 0.5},
    {"max_depth": 5, "learning_rate": 0.025, "min_child_weight": 40, "subsample": 0.75, "colsample_bytree": 0.70, "reg_alpha": 5.0, "reg_lambda": 30.0, "gamma": 0.5},
    {"max_depth": 6, "learning_rate": 0.025, "min_child_weight": 25, "subsample": 0.80, "colsample_bytree": 0.65, "reg_alpha": 3.0, "reg_lambda": 15.0, "gamma": 0.3},
    {"max_depth": 5, "learning_rate": 0.03, "min_child_weight": 20, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 1.0, "reg_lambda": 10.0, "gamma": 0.2},
)


def add_precomputed_interactions(X: pd.DataFrame) -> pd.DataFrame:
    """Add scale-free transit-to-noise interaction columns to 26-feature light-curve tables."""
    required = {"transit_depth_est", "flux_mad", "flux_std", "snr_est", "num_observations", "flux_median", "flux_min", "flux_max", "flux_p05", "flux_p01", "flux_p99", "flux_p95"}
    if not required.issubset(X.columns):
        return X.astype(float).copy()

    out = X.astype(float).copy()
    eps = 1e-9
    out["depth_over_mad"] = out["transit_depth_est"] / (out["flux_mad"] + eps)
    out["depth_over_std"] = out["transit_depth_est"] / (out["flux_std"] + eps)
    out["snr_per_obs"] = out["snr_est"] / np.sqrt(np.maximum(out["num_observations"], 1.0))
    out["dip_skew_ratio"] = (out["flux_median"] - out["flux_min"]) / (out["flux_max"] - out["flux_median"] + eps)
    out["p05_p01_tail"] = out["flux_p05"] - out["flux_p01"]
    out["p99_p95_tail"] = out["flux_p99"] - out["flux_p95"]
    out["tail_asymmetry"] = (out["flux_median"] - out["flux_p01"]) / (out["flux_p99"] - out["flux_median"] + eps)
    return out.replace([np.inf, -np.inf], np.nan)


def build_feature_matrix(df: pd.DataFrame, feature_mode: str = "flux15") -> tuple[pd.DataFrame, list[str]]:
    """Construct aligned feature matrix X without target or mission-specific metadata leakage."""
    mode = feature_mode.lower()
    physical_modes = {
        "physical_all": PHYSICAL_ALL_FEATURES,
        "physical_low_ks": PHYSICAL_LOW_KS_FEATURES,
        "physical_invariant": PHYSICAL_INVARIANT_FEATURES,
        "physical_invariant_alt": PHYSICAL_INVARIANT_ALT_FEATURES,
    }
    if mode in physical_modes:
        cols = physical_modes[mode]
        missing_phys = [c for c in cols if c not in df.columns]
        if missing_phys:
            raise KeyError(f"Missing {mode} features: {missing_phys}")
        X = df[list(cols)].astype(float).replace([np.inf, -np.inf], np.nan)
        return X, list(X.columns)

    if mode == "normalized" or all(c in df.columns for c in NORMALIZED_FEATURES):
        missing_norm = [c for c in NORMALIZED_FEATURES if c not in df.columns]
        if missing_norm:
            raise KeyError(f"Missing normalized features: {missing_norm}")
        X = df[list(NORMALIZED_FEATURES)].astype(float).replace([np.inf, -np.inf], np.nan)
        return X, list(X.columns)

    if all(c in df.columns for c in PHYSICAL_INVARIANT_FEATURES):
        X = df[list(PHYSICAL_INVARIANT_FEATURES)].astype(float).replace([np.inf, -np.inf], np.nan)
        return X, list(X.columns)

    missing = [c for c in BASE_FLUX_FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"Missing features: {missing}")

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
        X = df[list(BASE_FLUX_FEATURES)].astype(float).copy()
    elif mode == "ratios":
        X = ratio_df[list(RATIO_FEATURES)].astype(float).copy()
    elif mode == "both":
        X = pd.concat(
            [
                df[list(BASE_FLUX_FEATURES)].astype(float),
                ratio_df[[c for c in RATIO_FEATURES if c not in BASE_FLUX_FEATURES]],
            ],
            axis=1,
        )
    else:
        raise ValueError(f"Invalid feature mode: {mode}")

    X = X.replace([np.inf, -np.inf], np.nan)
    return X, list(X.columns)


def load_data(
    input_path: str | Path,
    feature_mode: str,
    val_fraction: float,
    seed: int,
    include_interactions: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, str]:
    """Load split parquet directory or unsplit aligned features CSV."""
    in_path = Path(input_path)

    if in_path.is_dir():
        X_tr = pd.read_parquet(in_path / "X_train.parquet").astype(float)
        y_tr = pd.read_parquet(in_path / "y_train.parquet")["binary_label"].to_numpy(dtype=np.int64)
        X_va = pd.read_parquet(in_path / "X_val.parquet").astype(float)
        y_va = pd.read_parquet(in_path / "y_val.parquet")["binary_label"].to_numpy(dtype=np.int64)
        if include_interactions:
            X_tr = add_precomputed_interactions(X_tr)
            X_va = add_precomputed_interactions(X_va)
        return X_tr, y_tr, X_va, y_va, "precomputed_26"

    df = pd.read_csv(in_path)
    df = df[df["Label"].isin([0, 1])].reset_index(drop=True)
    if feature_mode.startswith("physical"):
        eff_mode = feature_mode
    elif feature_mode == "normalized" or all(c in df.columns for c in NORMALIZED_FEATURES):
        eff_mode = "normalized"
    elif all(c in df.columns for c in PHYSICAL_INVARIANT_FEATURES):
        eff_mode = "physical_invariant"
    else:
        eff_mode = feature_mode
    X, _ = build_feature_matrix(df, eff_mode)
    y = df["Label"].to_numpy(dtype=np.int64)

    group_col = "KIC_ID" if "KIC_ID" in df.columns else ("TIC_ID" if "TIC_ID" in df.columns else None)
    if group_col and df[group_col].nunique() >= 4:
        gss = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        tr_idx, va_idx = next(gss.split(X, y, groups=df[group_col].astype(str)))
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(df))
        cut = max(1, int(round(len(df) * (1 - val_fraction))))
        tr_idx, va_idx = perm[:cut], perm[cut:]

    return X.iloc[tr_idx], y[tr_idx], X.iloc[va_idx], y[va_idx], eff_mode


def compute_metrics(y: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Compute binary classification metrics for a probability array."""
    preds = (probs >= threshold).astype(int)
    auc = roc_auc_score(y, probs) if len(np.unique(y)) > 1 else np.nan
    pr_auc = average_precision_score(y, probs) if len(np.unique(y)) > 1 else np.nan
    return {
        "threshold": round(float(threshold), 4),
        "samples": int(len(y)),
        "positives": int((y == 1).sum()),
        "negatives": int((y == 0).sum()),
        "roc_auc": round(float(auc), 4) if np.isfinite(auc) else None,
        "pr_auc": round(float(pr_auc), 4) if np.isfinite(pr_auc) else None,
        "accuracy": round(float(accuracy_score(y, preds)), 4),
        "precision": round(float(precision_score(y, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y, preds, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y, preds, labels=[0, 1]).tolist(),
    }


def find_thresholds(y: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Find optimal thresholds maximizing accuracy and F1 on validation probabilities.

    Breaks ties in favor of the threshold closest to 0.50.
    """
    grid = np.linspace(0.10, 0.90, 81)
    best_acc_idx = max(
        range(len(grid)),
        key=lambda i: (round(float(accuracy_score(y, probs >= grid[i])), 12), -abs(float(grid[i]) - 0.5)),
    )
    best_f1_idx = max(
        range(len(grid)),
        key=lambda i: (round(float(f1_score(y, probs >= grid[i], zero_division=0)), 12), -abs(float(grid[i]) - 0.5)),
    )
    return round(float(grid[best_acc_idx]), 4), round(float(grid[best_f1_idx]), 4)


def get_probabilities(booster: xgb.Booster, X: pd.DataFrame) -> np.ndarray:
    """Predict positive class probabilities directly from an XGBoost Booster."""
    dmatrix = xgb.DMatrix(X)
    return booster.predict(dmatrix)


def _train_single_iteration(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    input_path: str | Path,
    model_out: Path,
    meta_out: Path,
    metrics_out: Path,
    history_out: Path,
    importance_out: Path,
    run_log_out: Path,
    effective_mode: str,
    include_interactions: bool,
    n_estimators: int,
    max_depth: int,
    learning_rate: float,
    min_child_weight: float,
    subsample: float,
    colsample_bytree: float,
    reg_alpha: float,
    reg_lambda: float,
    gamma: float,
    early_stopping_rounds: int,
    balance_classes: bool,
    device: str,
    seed: int,
    resume_from: str | Path | None = None,
    iteration_label: int = 1,
) -> tuple[dict[str, Any], xgb.Booster]:
    """Train one XGBoost iteration, persist its artifacts, and return (meta, best_booster)."""
    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Training data must contain both classes.")

    spw = n_neg / n_pos if balance_classes else 1.0
    previous_booster = None
    previous_rounds = 0

    if resume_from:
        previous_path = Path(resume_from)
        if not previous_path.exists():
            raise FileNotFoundError(previous_path)
        previous_booster = xgb.Booster()
        previous_booster.load_model(previous_path)
        previous_rounds = previous_booster.num_boosted_rounds()
        if previous_booster.feature_names != list(X_tr.columns):
            raise ValueError("Previous model feature names do not match current training features.")

    clf = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_child_weight=min_child_weight,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        gamma=gamma,
        scale_pos_weight=spw,
        tree_method="hist",
        device=device,
        eval_metric=["auc", "logloss"],
        early_stopping_rounds=early_stopping_rounds,
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(
        X_tr,
        y_tr,
        eval_set=[(X_tr, y_tr), (X_va, y_va)],
        xgb_model=previous_booster,
        verbose=False,
    )

    booster = clf.get_booster()
    total_rounds = booster.num_boosted_rounds()
    best_iteration = getattr(clf, "best_iteration", total_rounds - 1)
    best_rounds = min(int(best_iteration) + 1, total_rounds)
    best_booster = booster[:best_rounds]

    model_out.parent.mkdir(parents=True, exist_ok=True)
    best_booster.save_model(model_out)

    tr_prob = get_probabilities(best_booster, X_tr)
    va_prob = get_probabilities(best_booster, X_va)
    best_acc_th, best_f1_th = find_thresholds(y_va, va_prob)

    train_m = compute_metrics(y_tr, tr_prob, 0.5)
    val_m = compute_metrics(y_va, va_prob, 0.5)
    val_acc_m = compute_metrics(y_va, va_prob, best_acc_th)
    val_f1_m = compute_metrics(y_va, va_prob, best_f1_th)

    evals = clf.evals_result()
    tr_eval = evals.get("validation_0", {})
    va_eval = evals.get("validation_1", {})
    n_rounds = len(va_eval.get("auc", []))
    history_df = pd.DataFrame(
        {
            "run_iteration": [iteration_label] * n_rounds,
            "tree_round": np.arange(previous_rounds + 1, previous_rounds + n_rounds + 1),
            "train_auc": tr_eval.get("auc", []),
            "val_auc": va_eval.get("auc", []),
            "train_logloss": tr_eval.get("logloss", []),
            "val_logloss": va_eval.get("logloss", []),
        }
    )
    history_out.parent.mkdir(parents=True, exist_ok=True)
    history_df.to_csv(history_out, index=False)

    scores = best_booster.get_score(importance_type="gain")
    imp_df = (
        pd.DataFrame(
            {
                "feature": list(X_tr.columns),
                "importance": [float(scores.get(c, 0.0)) for c in X_tr.columns],
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importance_out.parent.mkdir(parents=True, exist_ok=True)
    imp_df.to_csv(importance_out, index=False)

    meta = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "iteration_index": iteration_label,
        "input_path": str(input_path),
        "model_path": str(model_out),
        "metrics_path": str(metrics_out),
        "history_path": str(history_out),
        "importance_path": str(importance_out),
        "resumed_from": str(resume_from) if resume_from else None,
        "previous_rounds": previous_rounds,
        "current_total_rounds": total_rounds,
        "best_total_rounds": best_rounds,
        "new_rounds_added": total_rounds - previous_rounds,
        "feature_mode": effective_mode,
        "include_interactions": include_interactions,
        "feature_columns": list(X_tr.columns),
        "hyperparameters": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "min_child_weight": min_child_weight,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "gamma": gamma,
        },
        "balance_classes": balance_classes,
        "scale_pos_weight": round(float(spw), 4),
        "best_iteration": int(best_iteration),
        "best_accuracy_threshold": best_acc_th,
        "best_f1_threshold": best_f1_th,
        "train_metrics": train_m,
        "val_metrics": val_m,
        "val_metrics_at_best_accuracy_threshold": val_acc_m,
        "val_metrics_at_best_f1_threshold": val_f1_m,
        "top_features": imp_df.head(10).to_dict(orient="records"),
    }

    for path in (meta_out, metrics_out):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    run_log_out.parent.mkdir(parents=True, exist_ok=True)
    log_row = pd.DataFrame(
        [
            {
                "trained_at_utc": meta["trained_at_utc"],
                "iteration_index": iteration_label,
                "input_path": str(input_path),
                "feature_mode": effective_mode,
                "include_interactions": include_interactions,
                "max_depth": max_depth,
                "learning_rate": learning_rate,
                "best_rounds": best_rounds,
                "train_roc_auc": train_m["roc_auc"],
                "val_roc_auc": val_m["roc_auc"],
                "val_pr_auc": val_m["pr_auc"],
                "val_accuracy_0_5": val_m["accuracy"],
                "val_accuracy_best": val_acc_m["accuracy"],
                "val_f1_best": val_f1_m["f1"],
                "best_accuracy_threshold": best_acc_th,
                "best_f1_threshold": best_f1_th,
            }
        ]
    )
    if run_log_out.exists():
        log_row.to_csv(run_log_out, mode="a", header=False, index=False)
    else:
        log_row.to_csv(run_log_out, index=False)

    return meta, best_booster


def train_model(
    input_path: str | Path,
    model_out: str | Path = "models/xgboost_kepler.json",
    meta_out: str | Path = "models/xgboost_kepler_meta.json",
    metrics_out: str | Path = "models/xgboost_train_metrics.json",
    history_out: str | Path = "models/xgboost_training_history.csv",
    importance_out: str | Path = "models/xgboost_feature_importance.csv",
    run_log_out: str | Path = "models/training_metrics_log.csv",
    feature_mode: str = "flux15",
    val_fraction: float = 0.15,
    n_estimators: int = 1200,
    max_depth: int = 8,
    learning_rate: float = 0.04,
    early_stopping_rounds: int = 50,
    balance_classes: bool = False,
    device: str = "cpu",
    seed: int = 42,
    resume_from: str | Path | None = None,
    iterations: int = 1,
    include_interactions: bool = True,
) -> dict[str, Any]:
    """Run 1 or multiple hyperparameter-refinement iterations and save the best checkpoint."""
    X_tr, y_tr, X_va, y_va, effective_mode = load_data(
        input_path=input_path,
        feature_mode=feature_mode,
        val_fraction=val_fraction,
        seed=seed,
        include_interactions=include_interactions,
    )
    if list(X_tr.columns) != list(X_va.columns):
        raise ValueError("Training and validation features do not match.")

    total_iters = max(1, int(iterations))
    model_p = Path(model_out)
    meta_p = Path(meta_out)
    metrics_p = Path(metrics_out)
    history_p = Path(history_out)
    imp_p = Path(importance_out)
    run_log_p = Path(run_log_out)

    if total_iters == 1:
        meta, _ = _train_single_iteration(
            X_tr=X_tr,
            y_tr=y_tr,
            X_va=X_va,
            y_va=y_va,
            input_path=input_path,
            model_out=model_p,
            meta_out=meta_p,
            metrics_out=metrics_p,
            history_out=history_p,
            importance_out=imp_p,
            run_log_out=run_log_p,
            effective_mode=effective_mode,
            include_interactions=include_interactions and (effective_mode == "precomputed_26"),
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_child_weight=5 if max_depth >= 7 else 1,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_alpha=0.5,
            reg_lambda=2.0,
            gamma=0.1,
            early_stopping_rounds=early_stopping_rounds,
            balance_classes=balance_classes,
            device=device,
            seed=seed,
            resume_from=resume_from,
            iteration_label=1,
        )
        return meta

    best_score = -1.0
    best_meta: dict[str, Any] | None = None
    iteration_summaries: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="xgb_iters_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        profile_bank = CROSS_MISSION_PROFILES if effective_mode.startswith("physical") else ITERATION_PROFILES
        for idx in range(1, total_iters + 1):
            profile = profile_bank[(idx - 1) % len(profile_bank)]
            cand_model = tmp_root / f"iter_{idx}_model.json"
            cand_meta = tmp_root / f"iter_{idx}_meta.json"
            cand_metrics = tmp_root / f"iter_{idx}_metrics.json"
            cand_hist = tmp_root / f"iter_{idx}_hist.csv"
            cand_imp = tmp_root / f"iter_{idx}_imp.csv"

            cand = _train_single_iteration(
                X_tr=X_tr,
                y_tr=y_tr,
                X_va=X_va,
                y_va=y_va,
                input_path=input_path,
                model_out=cand_model,
                meta_out=cand_meta,
                metrics_out=cand_metrics,
                history_out=cand_hist,
                importance_out=cand_imp,
                run_log_out=run_log_p,
                effective_mode=effective_mode,
                include_interactions=include_interactions and (effective_mode == "precomputed_26"),
                n_estimators=n_estimators,
                max_depth=int(profile["max_depth"]),
                learning_rate=float(profile["learning_rate"]),
                min_child_weight=float(profile["min_child_weight"]),
                subsample=float(profile["subsample"]),
                colsample_bytree=float(profile["colsample_bytree"]),
                reg_alpha=float(profile["reg_alpha"]),
                reg_lambda=float(profile["reg_lambda"]),
                gamma=float(profile["gamma"]),
                early_stopping_rounds=early_stopping_rounds,
                balance_classes=balance_classes,
                device=device,
                seed=seed + idx - 1,
                resume_from=resume_from if idx == 1 else None,
                iteration_label=idx,
            )[0]

            val_auc = float(cand["val_metrics"]["roc_auc"] or 0.0)
            val_acc = float(cand["val_metrics"]["accuracy"])
            val_acc_best = float(cand["val_metrics_at_best_accuracy_threshold"]["accuracy"])
            score = val_auc + 0.05 * val_acc_best

            iteration_summaries.append(
                {
                    "iteration": idx,
                    "max_depth": profile["max_depth"],
                    "learning_rate": profile["learning_rate"],
                    "best_rounds": cand["best_total_rounds"],
                    "val_roc_auc": val_auc,
                    "val_accuracy_0_5": val_acc,
                    "val_accuracy_best": val_acc_best,
                    "val_f1_best": cand["val_metrics_at_best_f1_threshold"]["f1"],
                }
            )
            print(
                f"Iteration {idx}/{total_iters} (depth={profile['max_depth']}, lr={profile['learning_rate']}): "
                f"Val AUC={val_auc:.4f}, Val Acc@0.5={val_acc:.4f}, Val Acc@best={val_acc_best:.4f}"
            )

            if score > best_score:
                best_score = score
                best_meta = cand
                for src, dst in (
                    (cand_model, model_p),
                    (cand_hist, history_p),
                    (cand_imp, imp_p),
                ):
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(src.read_bytes())

    assert best_meta is not None
    best_meta["model_path"] = str(model_p)
    best_meta["metrics_path"] = str(metrics_p)
    best_meta["history_path"] = str(history_p)
    best_meta["importance_path"] = str(imp_p)
    best_meta["total_iterations_run"] = total_iters
    best_meta["selected_best_iteration"] = best_meta["iteration_index"]
    best_meta["iteration_comparison"] = iteration_summaries

    for path in (meta_p, metrics_p):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(best_meta, f, indent=2)

    return best_meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and iteratively tune XGBoost exoplanet classifier.")
    parser.add_argument("--input", default="data/features/kepler_full_xgb")
    parser.add_argument("--iterations", type=int, default=5, help="Number of tuning iterations (keeps best model).")
    parser.add_argument("--resume-from", default=None, help="Previous XGBoost model to warm-start from.")
    parser.add_argument("--model-out", default="models/xgboost_kepler.json")
    parser.add_argument("--meta-out", default="models/xgboost_kepler_meta.json")
    parser.add_argument("--metrics-out", default="models/xgboost_train_metrics.json")
    parser.add_argument("--history-out", default="models/xgboost_training_history.csv")
    parser.add_argument("--importance-out", default="models/xgboost_feature_importance.csv")
    parser.add_argument("--run-log-out", default="models/training_metrics_log.csv")
    parser.add_argument(
        "--feature-mode",
        default="flux15",
        choices=[
            "flux15",
            "ratios",
            "both",
            "normalized",
            "physical_invariant",
            "physical_low_ks",
            "physical_all",
            "physical_invariant_alt",
        ],
    )
    parser.add_argument("--no-interactions", action="store_true", help="Disable engineered interaction features.")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--n-estimators", type=int, default=1200)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--balance", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    meta = train_model(
        input_path=args.input,
        model_out=args.model_out,
        meta_out=args.meta_out,
        metrics_out=args.metrics_out,
        history_out=args.history_out,
        importance_out=args.importance_out,
        run_log_out=args.run_log_out,
        feature_mode=args.feature_mode,
        val_fraction=args.val_fraction,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        early_stopping_rounds=args.early_stopping_rounds,
        balance_classes=args.balance,
        device=args.device,
        seed=args.seed,
        resume_from=args.resume_from,
        iterations=args.iterations,
        include_interactions=not args.no_interactions,
    )
    print("\nBest Iteration Summary:")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

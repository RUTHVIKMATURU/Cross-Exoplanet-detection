"""End-to-end reproducible XGBoost cross-mission research, HPO, ablation, SHAP, and plotting suite."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import ks_2samp, spearmanr
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_xgboost import (  # noqa: E402
    NORMALIZED_FEATURES,
    PHYSICAL_ALL_FEATURES,
    PHYSICAL_INVARIANT_FEATURES,
    PHYSICAL_LOW_KS_FEATURES,
    build_feature_matrix,
    compute_metrics,
    find_thresholds,
    get_probabilities,
)


def full_split_report(
    y: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute row-level, classification_report, and optional star-level metrics."""
    preds = (probs >= threshold).astype(int)
    out: dict[str, Any] = {
        "row_metrics_at_threshold": compute_metrics(y, probs, threshold=threshold),
        "row_metrics_at_0_5": compute_metrics(y, probs, threshold=0.5),
        "classification_report_at_threshold": classification_report(
            y, preds, target_names=["Non-Planet (0)", "Planet (1)"], output_dict=True, zero_division=0
        ),
        "classification_report_at_0_5": classification_report(
            y, (probs >= 0.5).astype(int), target_names=["Non-Planet (0)", "Planet (1)"], output_dict=True, zero_division=0
        ),
    }
    if groups is not None:
        gdf = pd.DataFrame({"g": groups, "y": y, "p": probs}).groupby("g", sort=False).agg(
            y=("y", "max"), p=("p", "mean")
        )
        out["star_metrics_at_threshold"] = compute_metrics(
            gdf["y"].to_numpy(dtype=int), gdf["p"].to_numpy(dtype=float), threshold=threshold
        )
        out["star_metrics_at_0_5"] = compute_metrics(
            gdf["y"].to_numpy(dtype=int), gdf["p"].to_numpy(dtype=float), threshold=0.5
        )
        out["num_unique_stars"] = int(len(gdf))
    return out


def compute_psi(src: np.ndarray, tgt: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (unsupervised covariate shift magnitude)."""
    qs = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(src, qs))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    p_src = np.histogram(src, bins=edges)[0] / max(len(src), 1)
    p_tgt = np.histogram(tgt, bins=edges)[0] / max(len(tgt), 1)
    p_src = np.clip(p_src, 1e-4, 1.0)
    p_tgt = np.clip(p_tgt, 1e-4, 1.0)
    return float(np.sum((p_tgt - p_src) * np.log(p_tgt / p_src)))


def investigate_datasets(
    kn: pd.DataFrame,
    tn: pd.DataFrame,
    kp: pd.DataFrame,
    tp: pd.DataFrame,
    out_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Perform dataset investigation across baseline normalized and new physical feature tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    norm_cols = list(NORMALIZED_FEATURES)
    phys_cols = list(PHYSICAL_ALL_FEATURES)

    shift_rows = []
    for family, df_k, df_t, cols in [
        ("baseline_normalized", kn, tn, norm_cols),
        ("physical_engineered", kp, tp, phys_cols),
    ]:
        for c in cols:
            ks_v = df_k[c].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
            ts_v = df_t[c].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
            ks_stat = float(ks_2samp(ks_v, ts_v).statistic)
            psi_val = compute_psi(ks_v, ts_v)
            k_sp = float(spearmanr(df_k[c].fillna(df_k[c].median()), df_k["Label"]).statistic)
            k_uni = float(roc_auc_score(df_k["Label"], df_k[c].fillna(df_k[c].median())))
            k_med, k_iqr = float(np.median(ks_v)), float(np.percentile(ks_v, 75) - np.percentile(ks_v, 25))
            t_med, t_iqr = float(np.median(ts_v)), float(np.percentile(ts_v, 75) - np.percentile(ts_v, 25))
            k_out = float(np.mean((ks_v < np.percentile(ks_v, 1)) | (ks_v > np.percentile(ks_v, 99))))
            shift_rows.append(
                {
                    "family": family,
                    "feature": c,
                    "kepler_nans": int(df_k[c].isna().sum()),
                    "tess_nans": int(df_t[c].isna().sum()),
                    "ks_shift": round(ks_stat, 4),
                    "psi_shift": round(psi_val, 4),
                    "kepler_spearman_label": round(k_sp, 4),
                    "kepler_univariate_auc": round(max(k_uni, 1.0 - k_uni), 4),
                    "kepler_median": round(k_med, 6),
                    "kepler_iqr": round(k_iqr, 6),
                    "tess_median": round(t_med, 6),
                    "tess_iqr": round(t_iqr, 6),
                    "kepler_extreme_1pct_frac": round(k_out, 4),
                    "in_invariant_16": c in set(PHYSICAL_INVARIANT_FEATURES),
                    "in_low_ks_31": c in set(PHYSICAL_LOW_KS_FEATURES),
                }
            )
    shift_df = pd.DataFrame(shift_rows)
    shift_df.to_csv(out_dir / "feature_shift_summary.csv", index=False)

    kn[norm_cols].corr().round(4).to_csv(out_dir / "correlation_matrix_normalized.csv")
    kp[list(PHYSICAL_INVARIANT_FEATURES)].corr().round(4).to_csv(
        out_dir / "correlation_matrix_physical_invariant.csv"
    )

    # Unsupervised mission discriminator AUC (zero TESS labels!)
    def _mission_auc(df_k: pd.DataFrame, df_t: pd.DataFrame, cols: list[str]) -> float:
        Xk_s = df_k[cols].sample(n=min(4000, len(df_k)), random_state=42)
        Xt_s = df_t[cols]
        Xm = pd.concat([Xk_s, Xt_s], axis=0, ignore_index=True)
        ym = np.concatenate([np.zeros(len(Xk_s)), np.ones(len(Xt_s))])
        tr = np.arange(len(Xm)) % 5 != 0
        dc = xgb.XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42, n_jobs=-1)
        dc.fit(Xm.iloc[tr], ym[tr], verbose=False)
        return round(float(roc_auc_score(ym[~tr], dc.predict_proba(Xm.iloc[~tr])[:, 1])), 4)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "kepler": {
            "rows": int(len(kp)),
            "unique_stars": int(kp["KIC_ID"].nunique()),
            "positives": int((kp["Label"] == 1).sum()),
            "negatives": int((kp["Label"] == 0).sum()),
            "positive_rate": round(float(kp["Label"].mean()), 4),
            "duration_days_median": round(float(kp["Duration_Days"].median()), 3),
            "cadence_days_median": round(float(kp["Cadence_Days"].median()), 5),
            "original_points_median": int(kp["Original_Points"].median()),
            "missing_fraction_median": round(float(kp["Missing_Fraction"].median()), 4),
            "rows_per_star_median": float(kp.groupby("KIC_ID").size().median()),
            "mixed_label_stars": int((kp.groupby("KIC_ID")["Label"].nunique() > 1).sum()),
        },
        "tess": {
            "rows": int(len(tp)),
            "unique_stars": int(tp["TIC_ID"].nunique()),
            "positives": int((tp["Label"] == 1).sum()),
            "negatives": int((tp["Label"] == 0).sum()),
            "positive_rate": round(float(tp["Label"].mean()), 4),
            "duration_days_median": round(float(tp["Duration_Days"].median()), 3),
            "cadence_days_median": round(float(tp["Cadence_Days"].median()), 5),
            "original_points_median": int(tp["Original_Points"].median()),
            "missing_fraction_median": round(float(tp["Missing_Fraction"].median()), 4),
            "rows_per_star_median": float(tp.groupby("TIC_ID").size().median()),
            "mixed_label_stars": int((tp.groupby("TIC_ID")["Label"].nunique() > 1).sum()),
        },
        "unsupervised_mission_discriminator_auc": {
            "baseline_normalized_16": _mission_auc(kn, tn, norm_cols),
            "physical_all_59": _mission_auc(kp, tp, phys_cols),
            "physical_low_ks_31": _mission_auc(kp, tp, list(PHYSICAL_LOW_KS_FEATURES)),
            "physical_invariant_16": _mission_auc(kp, tp, list(PHYSICAL_INVARIANT_FEATURES)),
        },
    }
    with (out_dir / "dataset_investigation.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary, shift_df


def run_kepler_group_cv_hpo(
    kp: pd.DataFrame,
    tr_idx: np.ndarray,
    feature_cols: list[str],
    out_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run systematic 4-fold GroupKFold(KIC_ID) hyperparameter optimization strictly on Kepler training data."""
    X_pool = kp[feature_cols].iloc[tr_idx].reset_index(drop=True)
    y_pool = kp["Label"].to_numpy(dtype=np.int64)[tr_idx]
    g_pool = kp["KIC_ID"].to_numpy()[tr_idx]
    kic_series = kp["KIC_ID"].iloc[tr_idx].reset_index(drop=True)
    w_star_pool = (1.0 / np.maximum(kic_series.map(kic_series.value_counts()).to_numpy(dtype=np.float64), 1.0))
    w_star_pool = w_star_pool / np.mean(w_star_pool)

    gkf = GroupKFold(n_splits=4)
    folds = list(gkf.split(X_pool, y_pool, g_pool))

    candidates = [
        {"config_id": "cfg0_deep_baseline_like", "max_depth": 7, "learning_rate": 0.03, "min_child_weight": 6.0, "subsample": 0.85, "colsample_bytree": 0.75, "gamma": 0.1, "reg_alpha": 2.0, "reg_lambda": 8.0, "spw_mult": 1.0},
        {"config_id": "cfg1_shallow_d4_reg25", "max_depth": 4, "learning_rate": 0.03, "min_child_weight": 30.0, "subsample": 0.80, "colsample_bytree": 0.75, "gamma": 0.5, "reg_alpha": 5.0, "reg_lambda": 25.0, "spw_mult": 1.0},
        {"config_id": "cfg2_balanced_d5_mcw30", "max_depth": 5, "learning_rate": 0.025, "min_child_weight": 30.0, "subsample": 0.80, "colsample_bytree": 0.75, "gamma": 0.4, "reg_alpha": 3.0, "reg_lambda": 20.0, "spw_mult": 1.0},
        {"config_id": "cfg3_shallow_d3_heavy_reg", "max_depth": 3, "learning_rate": 0.04, "min_child_weight": 50.0, "subsample": 0.80, "colsample_bytree": 0.80, "gamma": 1.0, "reg_alpha": 8.0, "reg_lambda": 40.0, "spw_mult": 1.0},
        {"config_id": "cfg4_d6_col065_reg15", "max_depth": 6, "learning_rate": 0.025, "min_child_weight": 25.0, "subsample": 0.80, "colsample_bytree": 0.65, "gamma": 0.3, "reg_alpha": 3.0, "reg_lambda": 15.0, "spw_mult": 1.0},
        {"config_id": "cfg5_d5_spw075_calibrated", "max_depth": 5, "learning_rate": 0.025, "min_child_weight": 30.0, "subsample": 0.80, "colsample_bytree": 0.75, "gamma": 0.4, "reg_alpha": 3.0, "reg_lambda": 20.0, "spw_mult": 0.75},
        {"config_id": "cfg6_d4_heavy_reg50", "max_depth": 4, "learning_rate": 0.02, "min_child_weight": 60.0, "subsample": 0.70, "colsample_bytree": 0.65, "gamma": 1.0, "reg_alpha": 10.0, "reg_lambda": 50.0, "spw_mult": 1.0},
        {"config_id": "cfg7_d6_spw120", "max_depth": 6, "learning_rate": 0.02, "min_child_weight": 50.0, "subsample": 0.75, "colsample_bytree": 0.70, "gamma": 0.8, "reg_alpha": 6.0, "reg_lambda": 30.0, "spw_mult": 1.2},
        {"config_id": "cfg8_d8_regularized", "max_depth": 8, "learning_rate": 0.02, "min_child_weight": 35.0, "subsample": 0.75, "colsample_bytree": 0.65, "gamma": 0.5, "reg_alpha": 5.0, "reg_lambda": 25.0, "spw_mult": 1.0},
    ]

    rows = []
    for cfg in candidates:
        aucs, praucs, acc05s, rounds = [], [], [], []
        fit_params = {k: v for k, v in cfg.items() if k not in ("config_id", "spw_mult")}
        for f_tr, f_va in folds:
            yf_tr, yf_va = y_pool[f_tr], y_pool[f_va]
            raw_spw = float((yf_tr == 0).sum() / max((yf_tr == 1).sum(), 1))
            clf = xgb.XGBClassifier(
                n_estimators=1200,
                **fit_params,
                scale_pos_weight=raw_spw * cfg["spw_mult"],
                tree_method="hist",
                eval_metric="auc",
                early_stopping_rounds=50,
                random_state=42,
                n_jobs=-1,
            )
            clf.fit(
                X_pool.iloc[f_tr],
                yf_tr,
                sample_weight=w_star_pool[f_tr],
                eval_set=[(X_pool.iloc[f_va], yf_va)],
                verbose=False,
            )
            p_f = clf.predict_proba(X_pool.iloc[f_va])[:, 1]
            aucs.append(roc_auc_score(yf_va, p_f))
            praucs.append(average_precision_score(yf_va, p_f))
            acc05s.append(accuracy_score(yf_va, p_f >= 0.5))
            rounds.append(int(clf.best_iteration) + 1)

        rows.append(
            {
                **cfg,
                "cv_roc_auc_mean": round(float(np.mean(aucs)), 4),
                "cv_roc_auc_std": round(float(np.std(aucs)), 4),
                "cv_pr_auc_mean": round(float(np.mean(praucs)), 4),
                "cv_acc_0_5_mean": round(float(np.mean(acc05s)), 4),
                "median_best_rounds": int(np.median(rounds)),
            }
        )
        print(f"HPO {cfg['config_id']}: CV_AUC={rows[-1]['cv_roc_auc_mean']:.4f}, CV_PRAUC={rows[-1]['cv_pr_auc_mean']:.4f}, rounds={rows[-1]['median_best_rounds']}")

    hpo_df = pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)
    hpo_df.to_csv(out_dir / "hpo_cv_results.csv", index=False)
    best_shallow = [c for c in candidates if c["config_id"] == hpo_df.loc[hpo_df["max_depth"] <= 5, "config_id"].iloc[0]][0]
    return hpo_df, best_shallow


def build_cfm_flow_features(
    X_tr_df: pd.DataFrame,
    y_tr: np.ndarray,
    X_va_df: pd.DataFrame,
    X_te_df: pd.DataFrame,
    n_aug_pos: int = 15000,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """CFM-inspired linear-flow neighbor interpolation + GMM density log-ratio features (Kepler train only)."""
    scaler = RobustScaler()
    Xtr_s = np.clip(scaler.fit_transform(X_tr_df.to_numpy(dtype=np.float64)), -8.0, 8.0)
    Xva_s = np.clip(scaler.transform(X_va_df.to_numpy(dtype=np.float64)), -8.0, 8.0)
    Xte_s = np.clip(scaler.transform(X_te_df.to_numpy(dtype=np.float64)), -8.0, 8.0)

    gmm_pos = GaussianMixture(n_components=4, covariance_type="diag", reg_covar=1e-3, random_state=seed).fit(Xtr_s[y_tr == 1])
    gmm_neg = GaussianMixture(n_components=4, covariance_type="diag", reg_covar=1e-3, random_state=seed).fit(Xtr_s[y_tr == 0])
    pca = PCA(n_components=min(5, Xtr_s.shape[1]), random_state=seed).fit(Xtr_s)

    def _enrich(X_raw: pd.DataFrame, Xs: np.ndarray) -> pd.DataFrame:
        out = X_raw.copy().reset_index(drop=True)
        lp1 = gmm_pos.score_samples(Xs)
        lp0 = gmm_neg.score_samples(Xs)
        out["cfm_gmm_llr"] = np.clip(lp1 - lp0, -20.0, 20.0)
        pcs = pca.transform(Xs)
        for j in range(pcs.shape[1]):
            out[f"cfm_pca_{j+1}"] = pcs[:, j]
        return out

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_tr == 1)[0]
    X_pos_raw = X_tr_df.iloc[pos_idx].to_numpy(dtype=np.float64)
    X_pos_s = Xtr_s[pos_idx]
    nn = NearestNeighbors(n_neighbors=6, n_jobs=-1).fit(X_pos_s)
    _, nbrs = nn.kneighbors(X_pos_s)

    src_i = rng.integers(0, len(pos_idx), size=n_aug_pos)
    dst_i = nbrs[src_i, rng.integers(1, 6, size=n_aug_pos)]
    t_flow = rng.uniform(0.15, 0.85, size=(n_aug_pos, 1))
    X_flow_raw = (1.0 - t_flow) * X_pos_raw[src_i] + t_flow * X_pos_raw[dst_i]
    X_flow_df = pd.DataFrame(X_flow_raw, columns=X_tr_df.columns)
    X_flow_s = np.clip(scaler.transform(X_flow_raw), -8.0, 8.0)

    X_tr_aug_raw = pd.concat([X_tr_df.reset_index(drop=True), X_flow_df], axis=0, ignore_index=True)
    X_tr_aug_s = np.vstack([Xtr_s, X_flow_s])
    y_tr_aug = np.concatenate([y_tr, np.ones(n_aug_pos, dtype=y_tr.dtype)])

    return _enrich(X_tr_aug_raw, X_tr_aug_s), y_tr_aug, _enrich(X_va_df, Xva_s), _enrich(X_te_df, Xte_s)


def save_experiment_bundle(
    exp_dir: Path,
    exp_name: str,
    description: str,
    params: dict[str, Any],
    boosters: list[xgb.Booster],
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    g_va: np.ndarray,
    X_te: pd.DataFrame,
    y_te: np.ndarray,
    g_te: np.ndarray,
    p_tr: np.ndarray,
    p_va: np.ndarray,
    p_te: np.ndarray,
) -> dict[str, Any]:
    """Persist model(s), parameters, predictions, metrics, and classification reports for one experiment."""
    exp_dir.mkdir(parents=True, exist_ok=True)
    model_paths = []
    boosters[0].save_model(exp_dir / "model.json")
    model_paths.append(str(exp_dir / "model.json"))
    if len(boosters) > 1:
        model_paths = []
        for si, b in enumerate(boosters):
            mp = exp_dir / f"model_seed_{si+1}.json"
            b.save_model(mp)
            model_paths.append(str(mp))

    _, best_f1_th = find_thresholds(y_va, p_va)
    best_acc_th, _ = find_thresholds(y_va, p_va)
    # Use Kepler F1 threshold for cross-mission thresholded evaluation unless threshold=0.5
    th_eval = float(best_f1_th)

    k_tr_rep = full_split_report(y_tr, p_tr, threshold=0.5)
    k_va_rep = full_split_report(y_va, p_va, threshold=th_eval, groups=g_va)
    t_te_rep = full_split_report(y_te, p_te, threshold=th_eval, groups=g_te)

    pd.DataFrame({"KIC_ID": g_va, "Label": y_va, "pred_prob": p_va, "pred_label_kf1": (p_va >= th_eval).astype(int), "pred_label_0_5": (p_va >= 0.5).astype(int)}).to_csv(
        exp_dir / "kepler_val_predictions.csv", index=False
    )
    pd.DataFrame({"TIC_ID": g_te, "Label": y_te, "pred_prob": p_te, "pred_label_kf1": (p_te >= th_eval).astype(int), "pred_label_0_5": (p_te >= 0.5).astype(int)}).to_csv(
        exp_dir / "tess_test_predictions.csv", index=False
    )

    payload = {
        "experiment": exp_name,
        "description": description,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_features": int(X_va.shape[1]),
        "feature_columns": list(X_va.columns),
        "num_models_in_ensemble": len(boosters),
        "model_paths": model_paths,
        "kepler_val_best_accuracy_threshold": float(best_acc_th),
        "kepler_val_best_f1_threshold": float(best_f1_th),
        "hyperparameters": params,
        "kepler_train": k_tr_rep,
        "kepler_val": k_va_rep,
        "tess_test": t_te_rep,
    }
    with (exp_dir / "params.json").open("w", encoding="utf-8") as f:
        json.dump({"experiment": exp_name, "description": description, "feature_columns": list(X_va.columns), **params}, f, indent=2)
    with (exp_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def fit_xgb_run(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    X_te: pd.DataFrame,
    params: dict[str, Any],
    sample_weight: np.ndarray | None = None,
    seeds: tuple[int, ...] = (42,),
) -> tuple[list[xgb.Booster], np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Train 1 or more seeded XGBoost models and return boosters + averaged probabilities."""
    raw_spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    spw = raw_spw * float(params.get("spw_mult", 1.0)) if params.get("balance_classes", True) else 1.0
    fit_p = {k: v for k, v in params.items() if k not in ("spw_mult", "balance_classes", "star_weight", "config_id", "n_estimators", "early_stopping_rounds")}

    boosters, ptrs, pvas, ptes, rounds = [], [], [], [], []
    for s in seeds:
        clf = xgb.XGBClassifier(
            n_estimators=int(params.get("n_estimators", 1200)),
            **fit_p,
            scale_pos_weight=spw,
            tree_method="hist",
            eval_metric=["auc", "logloss"],
            early_stopping_rounds=int(params.get("early_stopping_rounds", 50)),
            random_state=int(s),
            n_jobs=-1,
        )
        clf.fit(X_tr, y_tr, sample_weight=sample_weight, eval_set=[(X_tr, y_tr), (X_va, y_va)], verbose=False)
        b = clf.get_booster()
        best_r = min(int(getattr(clf, "best_iteration", b.num_boosted_rounds() - 1)) + 1, b.num_boosted_rounds())
        best_b = b[:best_r]
        boosters.append(best_b)
        rounds.append(best_r)
        ptrs.append(get_probabilities(best_b, X_tr))
        pvas.append(get_probabilities(best_b, X_va))
        ptes.append(get_probabilities(best_b, X_te))

    return boosters, np.mean(ptrs, axis=0), np.mean(pvas, axis=0), np.mean(ptes, axis=0), rounds


def compute_importance_and_shap(
    booster: xgb.Booster,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    X_te: pd.DataFrame,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Compute Gain, Permutation Importance (Kepler Val), and exact TreeSHAP (Kepler Val & TESS Test)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = list(X_va.columns)

    gains = booster.get_score(importance_type="gain")
    weights = booster.get_score(importance_type="weight")
    covers = booster.get_score(importance_type="cover")

    # Wrapper for sklearn permutation_importance on Kepler Val ROC-AUC (subsample 8,000 rows for speed)
    rng = np.random.default_rng(42)
    sub_n = min(8000, len(X_va))
    sub_idx = rng.choice(len(X_va), size=sub_n, replace=False)

    class _BoosterProbEstimator(ClassifierMixin, BaseEstimator):
        classes_ = np.array([0, 1])

        def fit(self, X, y=None):
            return self

        def predict_proba(self, X):
            df_x = pd.DataFrame(X, columns=cols) if not isinstance(X, pd.DataFrame) else X
            p = get_probabilities(booster, df_x)
            return np.column_stack([1.0 - p, p])

    def _auc_scorer(est, X_cur, y_cur):
        return float(roc_auc_score(y_cur, est.predict_proba(X_cur)[:, 1]))

    perm_res = permutation_importance(
        _BoosterProbEstimator(),
        X_va.iloc[sub_idx],
        y_va[sub_idx],
        scoring=_auc_scorer,
        n_repeats=5,
        random_state=42,
        n_jobs=1,
    )

    # Exact TreeSHAP via XGBoost pred_contribs=True
    shap_va = booster.predict(xgb.DMatrix(X_va.iloc[sub_idx]), pred_contribs=True)[:, :-1]
    shap_te = booster.predict(xgb.DMatrix(X_te), pred_contribs=True)[:, :-1]

    imp_rows = []
    for j, c in enumerate(cols):
        imp_rows.append(
            {
                "feature": c,
                "xgb_gain": round(float(gains.get(c, 0.0)), 4),
                "xgb_weight": int(weights.get(c, 0)),
                "xgb_cover": round(float(covers.get(c, 0.0)), 2),
                "perm_auc_drop_mean": round(float(perm_res.importances_mean[j]), 5),
                "perm_auc_drop_std": round(float(perm_res.importances_std[j]), 5),
                "shap_mean_abs_kepler_val": round(float(np.mean(np.abs(shap_va[:, j]))), 5),
                "shap_mean_abs_tess_test": round(float(np.mean(np.abs(shap_te[:, j]))), 5),
            }
        )
    imp_df = pd.DataFrame(imp_rows).sort_values("shap_mean_abs_kepler_val", ascending=False).reset_index(drop=True)
    imp_df.to_csv(out_dir / "importance_gain_perm_shap.csv", index=False)

    shap_va_df = pd.DataFrame(shap_va, columns=cols)
    shap_te_df = pd.DataFrame(shap_te, columns=cols)
    shap_va_df.to_csv(out_dir / "shap_values_kepler_val_sample.csv", index=False)
    shap_te_df.to_csv(out_dir / "shap_values_tess_test.csv", index=False)
    return imp_df, shap_te_df, shap_va, shap_te


def generate_plots(
    plot_dir: Path,
    inv_summary: dict[str, Any],
    shift_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    hpo_df: pd.DataFrame,
    imp_df: pd.DataFrame,
    shap_va: np.ndarray,
    X_va_sample_cols: list[str],
    exp_payloads: dict[str, dict[str, Any]],
    exp_preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """Create 6 high-resolution analytical plots for report and reproducibility."""
    plot_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Plot 1: Class balance & domain shift
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    missions = ["Kepler (Train+Val)", "TESS (Unseen Test)"]
    pos_rates = [inv_summary["kepler"]["positive_rate"] * 100, inv_summary["tess"]["positive_rate"] * 100]
    neg_rates = [100 - pos_rates[0], 100 - pos_rates[1]]
    x = np.arange(len(missions))
    axes[0].bar(x, pos_rates, label="Planet (Label=1)", color="#2563eb", width=0.45)
    axes[0].bar(x, neg_rates, bottom=pos_rates, label="Non-Planet (Label=0)", color="#94a3b8", width=0.45)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(missions)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title(
        f"Class Imbalance & Prior Shift\nKepler n={inv_summary['kepler']['rows']:,} ({pos_rates[0]:.1f}% pos) | TESS n={inv_summary['tess']['rows']:,} ({pos_rates[1]:.1f}% pos)"
    )
    axes[0].legend(loc="lower right")

    m_aucs = inv_summary["unsupervised_mission_discriminator_auc"]
    labels_m = ["Raw Physical\n(59 feats)", "Baseline Norm\n(16 feats)", "Low-KS\n(31 feats)", "Adv-Invariant\n(16 feats)"]
    vals_m = [
        m_aucs["physical_all_59"],
        m_aucs["baseline_normalized_16"],
        m_aucs["physical_low_ks_31"],
        m_aucs["physical_invariant_16"],
    ]
    colors_m = ["#dc2626", "#f59e0b", "#3b82f6", "#16a34a"]
    bars = axes[1].bar(labels_m, vals_m, color=colors_m, width=0.55)
    axes[1].axhline(0.5, color="black", linestyle="--", linewidth=1, label="Domain-Invariant Ideal (0.50)")
    axes[1].set_ylim(0.45, 1.05)
    axes[1].set_ylabel("Unsupervised Mission Discriminator ROC-AUC")
    axes[1].set_title("Domain Shift Reduction (Kepler vs TESS, Zero Labels Used)")
    for b, v in zip(bars, vals_m):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontweight="bold")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "01_dataset_shift_and_class_balance.png", dpi=180)
    plt.close()

    # Plot 2: Experiment comparison across Kepler Val vs TESS Test
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    short_names = [
        "Baseline\nNorm16",
        "Baseline\nRatios10",
        "Physical\nAll 59",
        "Physical\nLowKS 31",
        "Adv-Inv\n16 Tuned",
        "Adv-Inv\n5-Seed Ens",
        "CFM Flow\nGMM+PCA",
    ]
    x = np.arange(len(comp_df))
    w = 0.35
    axes[0].bar(x - w / 2, comp_df["kepler_val_roc_auc"], width=w, label="Kepler Val ROC-AUC", color="#1d4ed8")
    axes[0].bar(x + w / 2, comp_df["tess_roc_auc"], width=w, label="TESS Test ROC-AUC", color="#059669")
    axes[0].axhline(0.5529, color="#059669", linestyle=":", label="Orig TESS Baseline (0.553)")
    axes[0].axhline(0.7419, color="#1d4ed8", linestyle=":", label="Orig Kepler Baseline (0.742)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, rotation=20, ha="right")
    axes[0].set_ylim(0.45, 0.88)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Experiment Progression: ROC-AUC (Kepler Val vs TESS Test)")
    axes[0].legend(fontsize=8)

    axes[1].bar(x - w / 2, comp_df["tess_pr_auc"], width=w, label="TESS Test PR-AUC", color="#0d9488")
    axes[1].bar(x + w / 2, comp_df["tess_acc_kf1"], width=w, label="TESS Acc (@Kepler F1 Th)", color="#f97316")
    axes[1].axhline(0.5828, color="#f97316", linestyle=":", label="Orig TESS Acc @KF1 (58.3%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, rotation=20, ha="right")
    axes[1].set_ylim(0.35, 0.85)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Unseen TESS Generalization: PR-AUC & Accuracy")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(plot_dir / "02_experiment_comparison.png", dpi=180)
    plt.close()

    # Plot 3: ROC & PR curves (Baseline Norm16 vs Physical All 59 vs Champion 5-Seed Ensemble)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    plot_keys = [
        ("exp0_baseline_normalized", "Exp 0: Baseline Norm16", "#94a3b8", "--"),
        ("exp2_physical_all_59", "Exp 2: Physical All-59", "#ef4444", "-."),
        ("exp5_physical_invariant_ensemble", "Exp 5: Adv-Invariant 5-Seed Ens", "#16a34a", "-"),
    ]
    for key, label, col, ls in plot_keys:
        y_va, p_va, y_te, p_te = exp_preds[key]
        fpr_k, tpr_k, _ = roc_curve(y_va, p_va)
        prec_k, rec_k, _ = precision_recall_curve(y_va, p_va)
        fpr_t, tpr_t, _ = roc_curve(y_te, p_te)
        prec_t, rec_t, _ = precision_recall_curve(y_te, p_te)
        axes[0, 0].plot(fpr_k, tpr_k, color=col, linestyle=ls, lw=2, label=f"{label} (AUC={roc_auc_score(y_va, p_va):.3f})")
        axes[0, 1].plot(rec_k, prec_k, color=col, linestyle=ls, lw=2, label=f"{label} (PR={average_precision_score(y_va, p_va):.3f})")
        axes[1, 0].plot(fpr_t, tpr_t, color=col, linestyle=ls, lw=2, label=f"{label} (AUC={roc_auc_score(y_te, p_te):.3f})")
        axes[1, 1].plot(rec_t, prec_t, color=col, linestyle=ls, lw=2, label=f"{label} (PR={average_precision_score(y_te, p_te):.3f})")

    for r in range(2):
        axes[r, 0].plot([0, 1], [0, 1], "k:", lw=1)
        axes[r, 0].set_xlabel("False Positive Rate")
        axes[r, 0].set_ylabel("True Positive Rate")
        axes[r, 1].set_xlabel("Recall")
        axes[r, 1].set_ylabel("Precision")
        axes[r, 0].legend(fontsize=8)
        axes[r, 1].legend(fontsize=8)
    axes[0, 0].set_title("Kepler Validation ROC Curve")
    axes[0, 1].set_title("Kepler Validation Precision-Recall Curve")
    axes[1, 0].set_title("Unseen TESS Test ROC Curve")
    axes[1, 1].set_title("Unseen TESS Test Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(plot_dir / "03_roc_and_pr_curves.png", dpi=180)
    plt.close()

    # Plot 4: Confusion matrices (Baseline vs Champion on Kepler Val and TESS Test)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5))
    cm_specs = [
        (0, 0, "exp0_baseline_normalized", "kepler_val", "Exp 0 Baseline — Kepler Val"),
        (0, 1, "exp5_physical_invariant_ensemble", "kepler_val", "Exp 5 Champion Ens — Kepler Val"),
        (1, 0, "exp0_baseline_normalized", "tess_test", "Exp 0 Baseline — TESS Test"),
        (1, 1, "exp5_physical_invariant_ensemble", "tess_test", "Exp 5 Champion Ens — TESS Test"),
    ]
    for r, c, ek, split, title in cm_specs:
        cm = np.array(exp_payloads[ek][split]["row_metrics_at_threshold"]["confusion_matrix"])
        acc = exp_payloads[ek][split]["row_metrics_at_threshold"]["accuracy"]
        th = exp_payloads[ek][split]["row_metrics_at_threshold"]["threshold"]
        im = axes[r, c].imshow(cm, cmap="Blues")
        axes[r, c].set_title(f"{title}\nAcc={acc:.3f} @ thresh={th:.2f}", fontsize=10)
        axes[r, c].set_xticks([0, 1])
        axes[r, c].set_yticks([0, 1])
        axes[r, c].set_xticklabels(["Pred 0", "Pred 1"])
        axes[r, c].set_yticklabels(["True 0", "True 1"])
        for i in range(2):
            for j in range(2):
                axes[r, c].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() * 0.55 else "black", fontweight="bold")
    plt.tight_layout()
    plt.savefig(plot_dir / "04_confusion_matrices.png", dpi=180)
    plt.close()

    # Plot 5: Gain vs Permutation vs TreeSHAP Importance
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    top_imp = imp_df.sort_values("shap_mean_abs_kepler_val", ascending=True)
    axes[0].barh(top_imp["feature"], top_imp["xgb_gain"], color="#2563eb")
    axes[0].set_title("XGBoost Split Gain")
    axes[1].barh(top_imp["feature"], top_imp["perm_auc_drop_mean"], color="#7c3aed")
    axes[1].set_title("Permutation Importance (Kepler Val AUC Drop)")
    axes[2].barh(top_imp["feature"], top_imp["shap_mean_abs_kepler_val"], alpha=0.85, label="Kepler Val", color="#059669")
    axes[2].barh(top_imp["feature"], top_imp["shap_mean_abs_tess_test"], alpha=0.55, label="TESS Test", color="#f59e0b")
    axes[2].set_title("Mean |TreeSHAP| Attribution")
    axes[2].legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "05_feature_importance_gain_perm_shap.png", dpi=180)
    plt.close()

    # Plot 6: 4-Fold GroupKFold HPO Sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    h_sorted = hpo_df.sort_values("cv_roc_auc_mean", ascending=True)
    axes[0].barh(h_sorted["config_id"], h_sorted["cv_roc_auc_mean"], xerr=h_sorted["cv_roc_auc_std"], color="#0284c7", capsize=3)
    axes[0].set_xlim(0.77, 0.80)
    axes[0].set_title("4-Fold Kepler GroupKFold HPO (ROC-AUC ± std)")
    axes[1].scatter(hpo_df["reg_lambda"], hpo_df["cv_roc_auc_mean"], c=hpo_df["max_depth"], s=110, cmap="viridis", edgecolor="black")
    for _, row in hpo_df.iterrows():
        axes[1].annotate(f"d={int(row['max_depth'])}", (row["reg_lambda"] + 0.8, row["cv_roc_auc_mean"]), fontsize=8)
    axes[1].set_xlabel("reg_lambda")
    axes[1].set_ylabel("Kepler 4-Fold CV ROC-AUC")
    axes[1].set_title("Depth vs L2 Regularization Sensitivity (Zero TESS Access)")
    plt.tight_layout()
    plt.savefig(plot_dir / "06_hpo_cv_sensitivity.png", dpi=180)
    plt.close()


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Run full reproducible XGBoost improvement & evaluation suite.")
    parser.add_argument("--out-dir", default="models/experiments", help="Experiment output root.")
    parser.add_argument("--skip-hpo", action="store_true", help="Reuse existing hpo_cv_results.csv if present.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1/6 Loading normalized, raw, and physical-time feature datasets...")
    kn = pd.read_csv("Kepler_excel_folder/kepler_normalized_features.csv")
    tn = pd.read_csv("Tess_excel_folder/tess_normalized_features.csv")
    kf = pd.read_csv("Kepler_excel_folder/kepler_features.csv")
    tf = pd.read_csv("Tess_excel_folder/tess_features.csv")
    kp = pd.read_csv("Kepler_excel_folder/kepler_physical_features.csv")
    tp = pd.read_csv("Tess_excel_folder/tess_physical_features.csv")

    print("2/6 Running dataset & domain-shift investigation...")
    inv_summary, shift_df = investigate_datasets(kn, tn, kp, tp, out_dir)

    # Identical grouped split across ALL experiments (prevents star leakage)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tr_idx, va_idx = next(gss.split(kp, kp["Label"], kp["KIC_ID"]))
    y_tr = kp["Label"].to_numpy(dtype=np.int64)[tr_idx]
    y_va = kp["Label"].to_numpy(dtype=np.int64)[va_idx]
    g_va = kp["KIC_ID"].to_numpy()[va_idx]
    y_te = tp["Label"].to_numpy(dtype=np.int64)
    g_te = tp["TIC_ID"].to_numpy()

    kic_tr = kp["KIC_ID"].iloc[tr_idx]
    w_star = (1.0 / np.maximum(kic_tr.map(kic_tr.value_counts()).to_numpy(dtype=np.float64), 1.0))
    w_star = w_star / np.mean(w_star)

    print("3/6 Running 4-fold Kepler GroupKFold HPO (Zero TESS label access)...")
    hpo_csv = out_dir / "hpo_cv_results.csv"
    if args.skip_hpo and hpo_csv.exists():
        hpo_df = pd.read_csv(hpo_csv)
        best_shallow = {
            "config_id": str(hpo_df.loc[hpo_df["max_depth"] <= 5, "config_id"].iloc[0]),
            "max_depth": int(hpo_df.loc[hpo_df["max_depth"] <= 5, "max_depth"].iloc[0]),
            "learning_rate": float(hpo_df.loc[hpo_df["max_depth"] <= 5, "learning_rate"].iloc[0]),
            "min_child_weight": float(hpo_df.loc[hpo_df["max_depth"] <= 5, "min_child_weight"].iloc[0]),
            "subsample": float(hpo_df.loc[hpo_df["max_depth"] <= 5, "subsample"].iloc[0]),
            "colsample_bytree": float(hpo_df.loc[hpo_df["max_depth"] <= 5, "colsample_bytree"].iloc[0]),
            "gamma": float(hpo_df.loc[hpo_df["max_depth"] <= 5, "gamma"].iloc[0]),
            "reg_alpha": float(hpo_df.loc[hpo_df["max_depth"] <= 5, "reg_alpha"].iloc[0]),
            "reg_lambda": float(hpo_df.loc[hpo_df["max_depth"] <= 5, "reg_lambda"].iloc[0]),
            "spw_mult": float(hpo_df.loc[hpo_df["max_depth"] <= 5, "spw_mult"].iloc[0]),
        }
    else:
        hpo_df, best_shallow = run_kepler_group_cv_hpo(kp, tr_idx, list(PHYSICAL_INVARIANT_FEATURES), out_dir)

    print("4/6 Running all 7 structured comparison experiments...")
    exp_payloads: dict[str, dict[str, Any]] = {}
    exp_preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    baseline_params = {"max_depth": 7, "learning_rate": 0.02, "min_child_weight": 6.0, "subsample": 0.85, "colsample_bytree": 0.75, "gamma": 0.1, "reg_alpha": 2.0, "reg_lambda": 8.0, "n_estimators": 1200, "early_stopping_rounds": 50, "balance_classes": True, "spw_mult": 1.0}
    tuned_shallow_params = {k: v for k, v in best_shallow.items() if k != "config_id"}
    tuned_shallow_params.update({"n_estimators": 1500, "early_stopping_rounds": 60, "balance_classes": True})

    specs = [
        ("exp0_baseline_normalized", "Original baseline: 16 bin-index normalized features, baseline hyperparams", kn, tn, list(NORMALIZED_FEATURES), baseline_params, None, (42,)),
        ("exp1_baseline_ratios", "Raw ratios baseline: 10 statistical ratios from kepler_features.csv", kf, tf, [c for c in build_feature_matrix(kf, "ratios")[1]], baseline_params, None, (42,)),
        ("exp2_physical_all_59", "All 59 physical-time + BLS + CDPP + morphology features (Kepler specialist)", kp, tp, list(PHYSICAL_ALL_FEATURES), tuned_shallow_params, None, (42,)),
        ("exp3_physical_low_ks_31", "Low-shift 31 physical features (KS < 0.28) + star-balanced weights", kp, tp, list(PHYSICAL_LOW_KS_FEATURES), tuned_shallow_params, w_star, (42,)),
        ("exp4_physical_invariant_16_tuned", "Adversarial domain-invariant 16 physical features + Kepler-CV tuned regularization", kp, tp, list(PHYSICAL_INVARIANT_FEATURES), tuned_shallow_params, w_star, (42,)),
        ("exp5_physical_invariant_ensemble", "Proposed champion: 5-seed ensemble on 16 adversarial mission-invariant features", kp, tp, list(PHYSICAL_INVARIANT_FEATURES), tuned_shallow_params, w_star, (42, 101, 202, 303, 404)),
    ]

    champion_boosters: list[xgb.Booster] = []
    for exp_name, desc, df_k, df_t, cols, cfg, sw, seeds in specs:
        if exp_name == "exp1_baseline_ratios":
            Xk_all, _ = build_feature_matrix(df_k, "ratios")
            Xt_all, _ = build_feature_matrix(df_t, "ratios")
            X_tr_e, X_va_e, X_te_e = Xk_all.iloc[tr_idx].reset_index(drop=True), Xk_all.iloc[va_idx].reset_index(drop=True), Xt_all.reset_index(drop=True)
        else:
            X_tr_e, X_va_e, X_te_e = df_k[cols].iloc[tr_idx].reset_index(drop=True), df_k[cols].iloc[va_idx].reset_index(drop=True), df_t[cols].reset_index(drop=True)

        boosters, p_tr, p_va, p_te, rounds = fit_xgb_run(X_tr_e, y_tr, X_va_e, y_va, X_te_e, cfg, sample_weight=sw, seeds=seeds)
        if exp_name == "exp5_physical_invariant_ensemble":
            champion_boosters = boosters
        p_save = {**cfg, "seeds": list(seeds), "best_rounds": rounds, "star_weighted": sw is not None}
        payload = save_experiment_bundle(out_dir / exp_name, exp_name, desc, p_save, boosters, X_tr_e, y_tr, X_va_e, y_va, g_va, X_te_e, y_te, g_te, p_tr, p_va, p_te)
        exp_payloads[exp_name] = payload
        exp_preds[exp_name] = (y_va, p_va, y_te, p_te)
        print(f"  [{exp_name}] K_Val AUC={payload['kepler_val']['row_metrics_at_threshold']['roc_auc']} | TESS AUC={payload['tess_test']['row_metrics_at_threshold']['roc_auc']}, TESS Acc@KF1={payload['tess_test']['row_metrics_at_threshold']['accuracy']}, TESS starAUC={payload['tess_test']['star_metrics_at_threshold']['roc_auc']}")

    # Exp 6: CFM-inspired flow + GMM/PCA hybrid
    inv_cols = list(PHYSICAL_INVARIANT_FEATURES)
    Xtr_cfm, y_tr_cfm, Xva_cfm, Xte_cfm = build_cfm_flow_features(
        kp[inv_cols].iloc[tr_idx].reset_index(drop=True), y_tr,
        kp[inv_cols].iloc[va_idx].reset_index(drop=True),
        tp[inv_cols].reset_index(drop=True), n_aug_pos=15000, seed=42
    )
    boosters_cfm, p_tr_cfm, p_va_cfm, p_te_cfm, rounds_cfm = fit_xgb_run(Xtr_cfm, y_tr_cfm, Xva_cfm, y_va, Xte_cfm, tuned_shallow_params, sample_weight=None, seeds=(42,))
    payload_cfm = save_experiment_bundle(
        out_dir / "exp6_cfm_flow_gmm_pca_hybrid",
        "exp6_cfm_flow_gmm_pca_hybrid",
        "2025 CFM-inspired k-NN linear flow positive augmentation + GMM log-ratio & PCA density features",
        {**tuned_shallow_params, "seeds": [42], "best_rounds": rounds_cfm, "n_aug_pos": 15000},
        boosters_cfm, Xtr_cfm[:len(y_tr)], y_tr, Xva_cfm, y_va, g_va, Xte_cfm, y_te, g_te,
        p_tr_cfm[:len(y_tr)], p_va_cfm, p_te_cfm,
    )
    exp_payloads["exp6_cfm_flow_gmm_pca_hybrid"] = payload_cfm
    exp_preds["exp6_cfm_flow_gmm_pca_hybrid"] = (y_va, p_va_cfm, y_te, p_te_cfm)
    print(f"  [exp6_cfm_flow_gmm_pca_hybrid] K_Val AUC={payload_cfm['kepler_val']['row_metrics_at_threshold']['roc_auc']} | TESS AUC={payload_cfm['tess_test']['row_metrics_at_threshold']['roc_auc']}, TESS Acc@KF1={payload_cfm['tess_test']['row_metrics_at_threshold']['accuracy']}")

    # Save champion cross-mission ensemble in models/ for CLI test_xgboost.py
    ens_model_paths = []
    for si, b in enumerate(champion_boosters):
        mp = Path(f"models/xgboost_cross_physical_invariant_seed_{si+1}.json")
        b.save_model(mp)
        ens_model_paths.append(str(mp))
    champion_boosters[0].save_model("models/xgboost_cross_physical_invariant.json")
    champ_payload = exp_payloads["exp5_physical_invariant_ensemble"]
    champ_meta = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": "Kepler_excel_folder/kepler_physical_features.csv",
        "model_path": "models/xgboost_cross_physical_invariant.json",
        "ensemble_model_paths": ens_model_paths,
        "feature_mode": "physical_invariant",
        "include_interactions": False,
        "feature_columns": list(PHYSICAL_INVARIANT_FEATURES),
        "best_total_rounds": int(np.median(champ_payload["hyperparameters"]["best_rounds"])),
        "best_accuracy_threshold": champ_payload["kepler_val_best_accuracy_threshold"],
        "best_f1_threshold": champ_payload["kepler_val_best_f1_threshold"],
        "hyperparameters": champ_payload["hyperparameters"],
        "train_metrics": champ_payload["kepler_train"]["row_metrics_at_0_5"],
        "val_metrics": champ_payload["kepler_val"]["row_metrics_at_0_5"],
        "val_metrics_at_best_f1_threshold": champ_payload["kepler_val"]["row_metrics_at_threshold"],
    }
    with Path("models/xgboost_cross_physical_invariant_meta.json").open("w", encoding="utf-8") as f:
        json.dump(champ_meta, f, indent=2)

    # Master comparison table
    comp_rows = []
    for name, pl in exp_payloads.items():
        tr05 = pl["kepler_train"]["row_metrics_at_0_5"]
        va05 = pl["kepler_val"]["row_metrics_at_0_5"]
        vak = pl["kepler_val"]["row_metrics_at_threshold"]
        vas = pl["kepler_val"]["star_metrics_at_threshold"]
        te05 = pl["tess_test"]["row_metrics_at_0_5"]
        tek = pl["tess_test"]["row_metrics_at_threshold"]
        tes = pl["tess_test"]["star_metrics_at_threshold"]
        comp_rows.append(
            {
                "experiment": name,
                "num_features": pl["num_features"],
                "kf1_threshold": pl["kepler_val_best_f1_threshold"],
                "kepler_train_acc_0_5": tr05["accuracy"],
                "kepler_train_roc_auc": tr05["roc_auc"],
                "kepler_val_roc_auc": va05["roc_auc"],
                "kepler_val_pr_auc": va05["pr_auc"],
                "kepler_val_acc_0_5": va05["accuracy"],
                "kepler_val_f1_kf1": vak["f1"],
                "kepler_val_star_auc": vas["roc_auc"],
                "tess_roc_auc": tek["roc_auc"],
                "tess_pr_auc": tek["pr_auc"],
                "tess_acc_0_5": te05["accuracy"],
                "tess_f1_0_5": te05["f1"],
                "tess_acc_kf1": tek["accuracy"],
                "tess_precision_kf1": tek["precision"],
                "tess_recall_kf1": tek["recall"],
                "tess_f1_kf1": tek["f1"],
                "tess_star_roc_auc": tes["roc_auc"],
                "tess_star_acc_kf1": tes["accuracy"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "experiment_comparison.csv", index=False)

    print("5/6 Computing Gain, Permutation Importance, and exact TreeSHAP...")
    imp_df, _, shap_va, _ = compute_importance_and_shap(
        champion_boosters[0],
        kp[list(PHYSICAL_INVARIANT_FEATURES)].iloc[va_idx].reset_index(drop=True),
        y_va,
        tp[list(PHYSICAL_INVARIANT_FEATURES)].reset_index(drop=True),
        out_dir / "feature_importance",
    )

    print("6/6 Generating diagnostic plots...")
    generate_plots(
        out_dir / "plots",
        inv_summary,
        shift_df,
        comp_df,
        hpo_df,
        imp_df,
        shap_va,
        list(PHYSICAL_INVARIANT_FEATURES),
        exp_payloads,
        exp_preds,
    )
    print(f"All experiments, importance tables, and plots complete in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()

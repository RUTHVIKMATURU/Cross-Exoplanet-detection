"""Train a 1D-CNN or LSTM exoplanet classifier on exported .npy sequences or light-curve CSVs."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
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


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        return torch, nn, DataLoader, TensorDataset
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for 1D-CNN and LSTM training. "
            "Install it on your GPU machine via `pip install torch`."
        ) from exc


def preprocess_sequence_matrix(
    raw_seq: np.ndarray,
    detrend: bool = True,
    savgol_window: int = 101,
) -> np.ndarray:
    """Interpolate NaNs, optionally detrend, and apply per-curve robust z-score normalization."""
    n_samples, seq_len = raw_seq.shape
    out = np.empty((n_samples, seq_len), dtype=np.float32)
    idx = np.arange(seq_len)

    eff_win = min(savgol_window, seq_len if seq_len % 2 == 1 else seq_len - 1)
    if eff_win <= 3:
        eff_win = 5

    for i in range(n_samples):
        row = raw_seq[i].astype(np.float64, copy=False)
        valid = np.isfinite(row)
        if valid.sum() == 0:
            out[i] = 0.0
            continue
        if valid.sum() == 1:
            out[i] = 0.0
            continue
        filled = row if valid.all() else np.interp(idx, idx[valid], row[valid])
        if detrend and seq_len > eff_win:
            trend = savgol_filter(filled, window_length=eff_win, polyorder=2)
            safe_trend = np.where(np.abs(trend) > 1e-6, trend, 1.0)
            filled = filled / safe_trend
        med = float(np.median(filled))
        mad = float(np.median(np.abs(filled - med)))
        scale = 1.4826 * mad if mad > 1e-9 else float(np.std(filled))
        if not np.isfinite(scale) or scale < 1e-9:
            scale = 1.0
        normed = np.clip((filled - med) / scale, -10.0, 10.0)
        out[i] = normed.astype(np.float32)

    return out[..., np.newaxis]


def load_sequence_splits(
    input_path: str | Path,
    val_fraction: float = 0.15,
    seed: int = 42,
    detrend_csv: bool = True,
    max_rows: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load (N, L, 1) X and (N,) y train/val arrays from an export directory or CSV."""
    in_path = Path(input_path)

    if in_path.is_dir():
        X_tr = np.load(in_path / "X_train.npy").astype(np.float32)
        y_tr = np.load(in_path / "y_train.npy").astype(np.int64)
        X_va = np.load(in_path / "X_val.npy").astype(np.float32)
        y_va = np.load(in_path / "y_val.npy").astype(np.int64)
        X_tr = preprocess_sequence_matrix(X_tr[:, :, 0], detrend=False)
        X_va = preprocess_sequence_matrix(X_va[:, :, 0], detrend=False)
        info = {
            "source_type": "npy_export_dir",
            "sequence_length": int(X_tr.shape[1]),
            "detrend_csv": False,
        }
        return X_tr, y_tr, X_va, y_va, info

    df = pd.read_csv(in_path, nrows=max_rows)
    if "Label" not in df.columns:
        raise KeyError(f"Expected 'Label' column in {in_path}")
    df = df[df["Label"].isin([0, 1])].reset_index(drop=True)

    flux_cols = [c for c in df.columns if c.startswith("Flux_")]
    if not flux_cols:
        raise KeyError(f"No Flux_* columns found in {in_path}")

    X_raw = df[flux_cols].to_numpy(dtype=np.float32)
    X_all = preprocess_sequence_matrix(X_raw, detrend=detrend_csv)
    y_all = df["Label"].to_numpy(dtype=np.int64)

    group_col = "KIC_ID" if "KIC_ID" in df.columns else ("TIC_ID" if "TIC_ID" in df.columns else None)
    if group_col and df[group_col].nunique() >= 4:
        gss = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        tr_idx, va_idx = next(gss.split(X_all, y_all, groups=df[group_col].astype(str)))
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(df))
        cut = max(1, int(round(len(df) * (1.0 - val_fraction))))
        tr_idx, va_idx = perm[:cut], perm[cut:]

    info = {
        "source_type": "lightcurve_csv",
        "sequence_length": int(X_all.shape[1]),
        "detrend_csv": detrend_csv,
    }
    return X_all[tr_idx], y_all[tr_idx], X_all[va_idx], y_all[va_idx], info


def build_sequence_model(model_type: str, seq_len: int):
    """Build PyTorch 1D-CNN or Bidirectional LSTM classifier returning logits."""
    _, nn, _, _ = _require_torch()
    kind = model_type.strip().lower()

    if kind == "cnn":

        class ExoplanetCNN1D(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv1d(1, 32, kernel_size=7, padding=3),
                    nn.BatchNorm1d(32),
                    nn.ReLU(),
                    nn.MaxPool1d(2),
                    nn.Conv1d(32, 64, kernel_size=5, padding=2),
                    nn.BatchNorm1d(64),
                    nn.ReLU(),
                    nn.MaxPool1d(2),
                    nn.Conv1d(64, 128, kernel_size=5, padding=2),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(16),
                )
                self.head = nn.Sequential(
                    nn.Flatten(),
                    nn.Dropout(0.3),
                    nn.Linear(128 * 16, 128),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(128, 1),
                )

            def forward(self, x):
                # Input (B, L, 1) -> Conv1d expects (B, 1, L)
                h = self.features(x.transpose(1, 2))
                return self.head(h).squeeze(-1)

        return ExoplanetCNN1D()

    if kind == "lstm":

        class ExoplanetLSTM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.stem = nn.Sequential(
                    nn.Conv1d(1, 32, kernel_size=5, stride=2, padding=2),
                    nn.ReLU(),
                    nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
                    nn.ReLU(),
                )
                self.lstm = nn.LSTM(
                    input_size=64,
                    hidden_size=64,
                    num_layers=2,
                    batch_first=True,
                    dropout=0.25,
                    bidirectional=True,
                )
                self.head = nn.Sequential(
                    nn.Dropout(0.3),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Linear(64, 1),
                )

            def forward(self, x):
                # Downsample sequence 4x with Conv stem -> (B, L/4, 64) for fast LSTM convergence
                h = self.stem(x.transpose(1, 2)).transpose(1, 2)
                out, _ = self.lstm(h)
                pooled = out.mean(dim=1)
                return self.head(pooled).squeeze(-1)

        return ExoplanetLSTM()

    raise ValueError(f"Unsupported model_type '{model_type}'. Choose 'cnn' or 'lstm'.")


def compute_binary_metrics(y: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Compute binary classification metrics."""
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
    """Find validation thresholds maximizing accuracy and F1 score."""
    grid = np.linspace(0.10, 0.90, 81)
    acc_scores = [accuracy_score(y, probs >= t) for t in grid]
    f1_scores = [f1_score(y, probs >= t, zero_division=0) for t in grid]
    return round(float(grid[int(np.argmax(acc_scores))]), 4), round(float(grid[int(np.argmax(f1_scores))]), 4)


def predict_probs(model, X: np.ndarray, batch_size: int, device) -> np.ndarray:
    """Run batched PyTorch forward pass and return sigmoid probabilities."""
    torch, _, DataLoader, TensorDataset = _require_torch()
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=batch_size, shuffle=False)
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for (bx,) in loader:
            logits = model(bx.to(device))
            probs = torch.sigmoid(logits).cpu().numpy()
            chunks.append(probs)
    return np.concatenate(chunks, axis=0)


def train_sequence_model(
    input_path: str | Path,
    model_type: str = "cnn",
    model_out: str | Path | None = None,
    meta_out: str | Path | None = None,
    metrics_out: str | Path | None = None,
    history_out: str | Path | None = None,
    run_log_out: str | Path = "models/sequence_metrics_log.csv",
    epochs: int = 25,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    patience: int = 6,
    val_fraction: float = 0.15,
    balance_classes: bool = False,
    detrend_csv: bool = True,
    device_pref: str = "auto",
    resume_from: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a 1D-CNN or LSTM classifier with validation early stopping and save best checkpoint."""
    torch, nn, DataLoader, TensorDataset = _require_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)

    kind = model_type.strip().lower()
    m_out = Path(model_out or f"models/{kind}_kepler.pt")
    meta_p = Path(meta_out or f"models/{kind}_kepler_meta.json")
    metrics_p = Path(metrics_out or f"models/{kind}_train_metrics.json")
    hist_p = Path(history_out or f"models/{kind}_training_history.csv")
    log_p = Path(run_log_out)

    X_tr, y_tr, X_va, y_va, info = load_sequence_splits(
        input_path=input_path,
        val_fraction=val_fraction,
        seed=seed,
        detrend_csv=detrend_csv,
    )

    if device_pref == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_pref)

    model = build_sequence_model(kind, seq_len=int(X_tr.shape[1])).to(device)
    if resume_from:
        ckpt = Path(resume_from)
        if not ckpt.exists():
            raise FileNotFoundError(ckpt)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device) if balance_classes else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=batch_size,
        shuffle=True,
    )

    best_auc = -1.0
    best_epoch = 0
    no_improve = 0
    history_rows: list[dict[str, Any]] = []
    m_out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)

        avg_loss = total_loss / max(len(X_tr), 1)
        va_probs = predict_probs(model, X_va, batch_size=batch_size, device=device)
        va_metrics = compute_binary_metrics(y_va, va_probs, threshold=0.5)
        va_auc = float(va_metrics["roc_auc"] or 0.0)
        scheduler.step(va_auc)

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 5),
                "val_roc_auc": va_auc,
                "val_pr_auc": va_metrics["pr_auc"],
                "val_accuracy": va_metrics["accuracy"],
                "val_f1": va_metrics["f1"],
            }
        )
        print(
            f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | "
            f"val_auc={va_auc:.4f} | val_acc={va_metrics['accuracy']:.4f}"
        )

        if va_auc > best_auc:
            best_auc = va_auc
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), m_out)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch} (val_auc={best_auc:.4f})")
                break

    model.load_state_dict(torch.load(m_out, map_location=device, weights_only=True))
    tr_probs = predict_probs(model, X_tr, batch_size=batch_size, device=device)
    va_probs = predict_probs(model, X_va, batch_size=batch_size, device=device)
    best_acc_th, best_f1_th = find_thresholds(y_va, va_probs)

    hist_p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history_rows).to_csv(hist_p, index=False)

    train_m = compute_binary_metrics(y_tr, tr_probs, 0.5)
    val_m = compute_binary_metrics(y_va, va_probs, 0.5)
    val_acc_m = compute_binary_metrics(y_va, va_probs, best_acc_th)
    val_f1_m = compute_binary_metrics(y_va, va_probs, best_f1_th)

    meta = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": kind,
        "device_used": str(device),
        "input_path": str(input_path),
        "source_type": info["source_type"],
        "sequence_length": info["sequence_length"],
        "detrend_csv": info["detrend_csv"],
        "model_path": str(m_out),
        "history_path": str(hist_p),
        "metrics_path": str(metrics_p),
        "balance_classes": balance_classes,
        "best_epoch": best_epoch,
        "best_accuracy_threshold": best_acc_th,
        "best_f1_threshold": best_f1_th,
        "train_metrics": train_m,
        "val_metrics": val_m,
        "val_metrics_at_best_accuracy_threshold": val_acc_m,
        "val_metrics_at_best_f1_threshold": val_f1_m,
    }

    for p in (meta_p, metrics_p):
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    log_p.parent.mkdir(parents=True, exist_ok=True)
    log_row = pd.DataFrame(
        [
            {
                "trained_at_utc": meta["trained_at_utc"],
                "model_type": kind,
                "input_path": str(input_path),
                "sequence_length": info["sequence_length"],
                "best_epoch": best_epoch,
                "train_roc_auc": train_m["roc_auc"],
                "val_roc_auc": val_m["roc_auc"],
                "val_accuracy_0_5": val_m["accuracy"],
                "val_accuracy_best": val_acc_m["accuracy"],
                "val_f1_best": val_f1_m["f1"],
            }
        ]
    )
    if log_p.exists():
        log_row.to_csv(log_p, mode="a", header=False, index=False)
    else:
        log_row.to_csv(log_p, index=False)

    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PyTorch 1D-CNN or LSTM on exoplanet light curves.")
    parser.add_argument("--model", required=True, choices=["cnn", "lstm"], help="Sequence architecture.")
    parser.add_argument(
        "--input",
        required=True,
        help="Path to export directory (with X_train.npy) or lightcurves CSV (e.g., Kepler_excel_folder/kepler_lightcurves.csv).",
    )
    parser.add_argument("--model-out", default=None)
    parser.add_argument("--meta-out", default=None)
    parser.add_argument("--metrics-out", default=None)
    parser.add_argument("--history-out", default=None)
    parser.add_argument("--run-log-out", default="models/sequence_metrics_log.csv")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--balance", action="store_true")
    parser.add_argument("--no-detrend", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    meta = train_sequence_model(
        input_path=args.input,
        model_type=args.model,
        model_out=args.model_out,
        meta_out=args.meta_out,
        metrics_out=args.metrics_out,
        history_out=args.history_out,
        run_log_out=args.run_log_out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        patience=args.patience,
        val_fraction=args.val_fraction,
        balance_classes=args.balance,
        detrend_csv=not args.no_detrend,
        device_pref=args.device,
        resume_from=args.resume_from,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

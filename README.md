# Cross-Mission Exoplanet Detection (`exoplanet-pipeline`)

Data pipeline to download, clean, validate, and export NASA **Kepler** (training) and **TESS** (testing) light curves for **1D-CNN**, **LSTM**, and **XGBoost**.

---

## Folder Structure

```text
exoplanet-pipeline/
├── config/                 # YAML configs (settings, download, preprocessing)
├── data/                   # Local datasets (raw, interim, processed, features, metadata, manifests)
├── logs/                   # Execution logs
├── notebooks/              # Jupyter notebooks
├── scripts/                # CLI scripts
├── src/exoplanet_pipeline/ # Core package
├── tests/                  # Unit tests
├── pyproject.toml          # Package configuration
└── requirements.txt        # Python dependencies
```

---

## Prerequisites

- **Windows 10 / 11** with **PowerShell**
- **Python 3.11+**
- **Git for Windows**
- Place `kepler.csv` one folder above `exoplanet-pipeline` (or pass its path to `--input`).

---

## Setup & Installation

Clone the repository:

```powershell
git clone https://github.com/RUTHVIKMATURU/Cross-Exoplanet-detection.git exoplanet-pipeline
```

Enter the project folder:

```powershell
cd exoplanet-pipeline
```

Allow PowerShell script activation (run once if blocked):

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Upgrade `pip`:

```powershell
python -m pip install --upgrade pip
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Install the package in editable mode:

```powershell
pip install --no-deps -e .
```

Verify the setup:

```powershell
python -m exoplanet_pipeline.config
```

Run tests:

```powershell
pytest
```

---

## Run & Continue the Workflow

Always activate `.venv` before running any command:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 1. Prepare Catalogs (Full + 200/200 Sample)

Generates `data/interim/kepler_full_labeled.csv` and `data/interim/kepler_sample_200pos_200neg.csv`:

```powershell
python -m exoplanet_pipeline.acquisition.dataset_ingestor --input "..\kepler.csv" --mission Kepler --sample-pos 200 --sample-neg 200
```

### 2. Download or Resume Light Curves

Download the `200+200` pilot sample:

```powershell
python scripts/download.py --input data/interim/kepler_sample_200pos_200neg.csv --mission Kepler --workers 8
```

Download or resume the full dataset (automatically skips already-downloaded targets):

```powershell
python scripts/download.py --input data/interim/kepler_full_labeled.csv --mission Kepler --workers 8
```

Retry failed targets if any network errors occur:

```powershell
python scripts/update_dataset.py --mission Kepler --retry-failed
```

### 3. Preprocess Light Curves

Preprocess the `200+200` pilot sample (or replace with `kepler_full_labeled.csv` for the full dataset). Both `phase_folding` and `resampling` (`1024` steps) are enabled in `config/preprocessing.yaml` for **1D-CNN**, **LSTM**, and **XGBoost**:

```powershell
python scripts/preprocess.py --mission Kepler --input data/interim/kepler_sample_200pos_200neg.csv --workers 8
```

### 4. Validate Dataset

Generate quality reports and plots for the `200+200` sample (or pass `kepler_full_labeled.csv`):

```powershell
python scripts/validate.py --mission Kepler --input data/interim/kepler_sample_200pos_200neg.csv
```

### 5. Export Model-Ready Datasets

Export **XGBoost** directly from raw FITS for the `200+200` pilot sample (skips Step 3):

```powershell
python scripts/export_dataset.py --mission Kepler --model xgboost --input data/interim/kepler_sample_200pos_200neg.csv --workers 8 --seed 42 --output-dir data/features/kepler_sample_200pos_200neg_xgb
```

Export **XGBoost** directly from raw FITS for the full dataset (skips Step 3):

```powershell
python scripts/export_dataset.py --mission Kepler --model xgboost --input data/interim/kepler_full_labeled.csv --workers 8 --seed 42 --output-dir data/features/kepler_full_xgb
```

Or export **1D-CNN**, **LSTM**, and **XGBoost** together after running Step 3:

```powershell
python scripts/export_dataset.py --mission Kepler --model all --seed 42
```

Export unsplit Kepler CSVs matching the `Tess_excel_folder` schema into `Kepler_excel_folder`:

```powershell
python scripts/export_aligned_kepler.py --mission Kepler --input data/interim/kepler_full_labeled.csv --output-dir Kepler_excel_folder --workers 8
```

Export **TESS** evaluation split (`target_test`) after downloading and preprocessing TESS data:

```powershell
python scripts/export_dataset.py --mission TESS --model all
```

---

## How to Train & Test XGBoost

Always activate `.venv` before running training or testing commands:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Option 1: Train & Test on Kepler (`200+200` Pilot Sample or Full Dataset)

Quick test on the `200+200` pilot sample (`5` tuning iterations, keeps best validation model):

```powershell
python scripts/train_xgboost.py --input data/features/kepler_sample_200pos_200neg_xgb --iterations 5
```

Full Kepler dataset training on CPU (`5` tuning iterations, saves model + metrics to `models/`):

```powershell
python scripts/train_xgboost.py --input data/features/kepler_full_xgb --iterations 5
```

Full Kepler dataset training on NVIDIA GPU (`--device cuda`):

```powershell
python scripts/train_xgboost.py --input data/features/kepler_full_xgb --iterations 5 --device cuda
```

Continue improving the saved model by warm-starting another training pass at a lower learning rate:

```powershell
python scripts/train_xgboost.py --input data/features/kepler_full_xgb --resume-from models/xgboost_kepler.json --iterations 1 --learning-rate 0.02 --n-estimators 400
```

Test the trained model on the matching test split (auto-detects test set from training metadata, saves `models/test_predictions.csv`, `models/test_metrics.json`, and `models/testing_metrics_log.csv`):

```powershell
python scripts/test_xgboost.py
```

Or explicitly pass a specific test directory:

```powershell
python scripts/test_xgboost.py --input data/features/kepler_full_xgb
```

### Option 2: Cross-Mission Train on Kepler CSV -> Test on TESS CSV

Train `5` iterations on `Kepler_excel_folder/kepler_features.csv` using scale-invariant ratio features:

```powershell
python scripts/train_xgboost.py --input Kepler_excel_folder/kepler_features.csv --feature-mode ratios --iterations 5
```

Evaluate the cross-mission model on `Tess_excel_folder/tess_features.csv`:

```powershell
python scripts/test_xgboost.py --input Tess_excel_folder/tess_features.csv
```

View saved training run comparisons and test metrics logs anytime:

```powershell
Import-Csv models/training_metrics_log.csv | Format-Table -AutoSize
```

```powershell
Import-Csv models/testing_metrics_log.csv | Format-Table -AutoSize
```

---

## Load Sequence Arrays for 1D-CNN and LSTM

After running Step 3 and Step 5 (`--model all`), load the exported `.npy` tensors (shape `(N, 1024, 1)`) from `data/processed/kepler/exports/` inside your training script:

```python
import numpy as np

export_dir = "data/processed/kepler/exports/<cnn_or_lstm_run_folder>"

X_train = np.load(f"{export_dir}/X_train.npy")
y_train = np.load(f"{export_dir}/y_train.npy")
X_val = np.load(f"{export_dir}/X_val.npy")
y_val = np.load(f"{export_dir}/y_val.npy")
X_test = np.load(f"{export_dir}/X_test.npy")
y_test = np.load(f"{export_dir}/y_test.npy")

print("Train shape:", X_train.shape, y_train.shape)
```

---

## Continue on Another Windows PC

Archive downloaded data on the source PC:

```powershell
tar.exe -a -cf ..\exoplanet_data_transfer.zip data\raw data\interim data\manifests data\metadata
```

After completing **Setup & Installation** on the new PC, extract the archive and resume Step 2:

```powershell
tar.exe -xf ..\exoplanet_data_transfer.zip
```

Pull the latest code updates anytime:

```powershell
git pull origin main
```

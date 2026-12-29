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

### Option 2: Cross-Mission Train on Kepler CSV -> Test on TESS CSV (Recommended)

Extract the `59` physical-time detrended, CDPP, BLS-periodogram, and transit morphology features from `Kepler_excel_folder/kepler_lightcurves.csv` and `Tess_excel_folder/tess_lightcurves.csv` (uses each curve's actual `Duration_Days` instead of raw bin counts):

```powershell
python scripts/prepare_normalized_features.py --input Kepler_excel_folder/kepler_lightcurves.csv --output Kepler_excel_folder/kepler_physical_features.csv --feature-set physical --workers 8
```

```powershell
python scripts/prepare_normalized_features.py --input Tess_excel_folder/tess_lightcurves.csv --output Tess_excel_folder/tess_physical_features.csv --feature-set physical --workers 8
```

Train `5` regularized cross-mission iterations on Kepler using the `16` domain-invariant physical features (`--feature-mode physical_invariant` + `--balance`):

```powershell
python scripts/train_xgboost.py --input Kepler_excel_folder/kepler_physical_features.csv --feature-mode physical_invariant --iterations 5 --balance --model-out models/xgboost_cross_physical_invariant.json --meta-out models/xgboost_cross_physical_invariant_meta.json
```

Test the trained model on TESS (`Tess_excel_folder/tess_physical_features.csv`) using the Kepler validation F1 threshold (`--threshold auto_f1`):

```powershell
python scripts/test_xgboost.py --input Tess_excel_folder/tess_physical_features.csv --model models/xgboost_cross_physical_invariant.json --meta models/xgboost_cross_physical_invariant_meta.json --threshold auto_f1
```

Or run the full reproducible HPO, 7-experiment comparison, 5-seed champion ensemble, Gain/Permutation/TreeSHAP importance, and plots pipeline in one step:

```powershell
python scripts/run_xgboost_experiments.py
```

View saved experiment comparisons, training logs, and TESS test logs anytime:

```powershell
Import-Csv models/experiments/experiment_comparison.csv | Format-Table -AutoSize
```

```powershell
Import-Csv models/training_metrics_log.csv | Format-Table -AutoSize
```

```powershell
Import-Csv models/testing_metrics_log.csv | Format-Table -AutoSize
```

*(Legacy Option)* Train and test using the older `16` bin-index normalized features instead of physical-time features:

```powershell
python scripts/prepare_normalized_features.py --input Kepler_excel_folder/kepler_lightcurves.csv --output Kepler_excel_folder/kepler_normalized_features.csv --feature-set normalized --workers 8
```

```powershell
python scripts/prepare_normalized_features.py --input Tess_excel_folder/tess_lightcurves.csv --output Tess_excel_folder/tess_normalized_features.csv --feature-set normalized --workers 8
```

```powershell
python scripts/train_xgboost.py --input Kepler_excel_folder/kepler_normalized_features.csv --feature-mode normalized --iterations 5 --balance --model-out models/xgboost_cross_normalized.json --meta-out models/xgboost_cross_normalized_meta.json
```

```powershell
python scripts/test_xgboost.py --input Tess_excel_folder/tess_normalized_features.csv --model models/xgboost_cross_normalized.json --meta models/xgboost_cross_normalized_meta.json --threshold auto_f1
```

---

## How to Train & Test 1D-CNN and LSTM (PyTorch / GPU PC)

Install PyTorch once inside your activated `.venv` on your college GPU PC (or laptop):

```powershell
pip install torch
```

### Option 1: Train & Test Cross-Mission on Light-Curve CSVs (Kepler -> TESS)

Train **1D-CNN** on `Kepler_excel_folder/kepler_lightcurves.csv` (automatically interpolates `NaN` gaps, detrends, normalizes per curve, uses GPU if available, and saves best weights + metrics to `models/`):

```powershell
python scripts/train_sequence_model.py --model cnn --input Kepler_excel_folder/kepler_lightcurves.csv --epochs 25 --batch-size 128 --balance --device auto
```

Test **1D-CNN** on `Tess_excel_folder/tess_lightcurves.csv`:

```powershell
python scripts/test_sequence_model.py --model cnn --input Tess_excel_folder/tess_lightcurves.csv --threshold auto_f1
```

Train **LSTM** on `Kepler_excel_folder/kepler_lightcurves.csv`:

```powershell
python scripts/train_sequence_model.py --model lstm --input Kepler_excel_folder/kepler_lightcurves.csv --epochs 25 --batch-size 128 --balance --device auto
```

Test **LSTM** on `Tess_excel_folder/tess_lightcurves.csv`:

```powershell
python scripts/test_sequence_model.py --model lstm --input Tess_excel_folder/tess_lightcurves.csv --threshold auto_f1
```

### Option 2: Train & Test on Phase-Folded `.npy` Exports

After running Step 3 and Step 5 (`--model all`), replace `<export_folder>` with the generated folder inside `data/processed/kepler/exports/` (for example `data/processed/kepler/exports/cnn_export_...`):

```powershell
python scripts/train_sequence_model.py --model cnn --input data/processed/kepler/exports/<cnn_export_folder> --epochs 25 --batch-size 128 --device auto
```

```powershell
python scripts/test_sequence_model.py --model cnn --input data/processed/kepler/exports/<cnn_export_folder>
```

```powershell
python scripts/train_sequence_model.py --model lstm --input data/processed/kepler/exports/<lstm_export_folder> --epochs 25 --batch-size 128 --device auto
```

```powershell
python scripts/test_sequence_model.py --model lstm --input data/processed/kepler/exports/<lstm_export_folder>
```

View saved sequence training runs anytime:

```powershell
Import-Csv models/sequence_metrics_log.csv | Format-Table -AutoSize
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

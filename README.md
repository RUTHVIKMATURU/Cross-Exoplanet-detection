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
- Place `cumulative_2026.11.28_23.06.50.csv` one folder above `exoplanet-pipeline` (or pass its path to `--input`).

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
python -m exoplanet_pipeline.acquisition.dataset_ingestor --input "..\cumulative_2026.11.28_23.06.50.csv" --mission Kepler --sample-pos 200 --sample-neg 200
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

Preprocess the `200+200` pilot sample (or replace with `kepler_full_labeled.csv` for the full dataset). For **1D-CNN / LSTM**, set `phase_folding.enabled: true` and `resampling.enabled: true` in `config/preprocessing.yaml` first:

```powershell
python scripts/preprocess.py --mission Kepler --input data/interim/kepler_sample_200pos_200neg.csv
```

### 4. Validate Dataset

Generate quality reports and plots for the `200+200` sample (or pass `kepler_full_labeled.csv`):

```powershell
python scripts/validate.py --mission Kepler --input data/interim/kepler_sample_200pos_200neg.csv
```

### 5. Export Model-Ready Datasets

Export **XGBoost** train/val/test files:

```powershell
python scripts/export_dataset.py --mission Kepler --model xgboost --seed 42
```

Export **1D-CNN**, **LSTM**, and **XGBoost** together:

```powershell
python scripts/export_dataset.py --mission Kepler --model all --seed 42
```

Export **TESS** evaluation split (`target_test`):

```powershell
python scripts/export_dataset.py --mission TESS --model all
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

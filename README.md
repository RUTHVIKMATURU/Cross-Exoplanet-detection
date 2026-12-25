# Cross-Mission Exoplanet Detection Pipeline (`exoplanet-pipeline`)

A reproducible Python data pipeline that prepares NASA **Kepler** and **TESS** light curves for exoplanet transit detection models (**1D-CNN**, **LSTM**, and **XGBoost**).

- **Training domain:** NASA Kepler light curves (`CONFIRMED` vs `FALSE POSITIVE`).
- **Evaluation domain:** NASA TESS light curves (`target_test`, kept separate for cross-mission testing).
- **Key safeguards:** Keeps raw `.fits` files untouched, groups train/val/test splits by host star (`target_id`) so stars never leak across splits, and removes catalog-only leakage fields from training features.

---

## Folder Structure

```text
exoplanet-pipeline/
├── config/                 # YAML configuration files (settings.yaml, download.yaml, preprocessing.yaml)
├── data/                   # Local datasets (ignored by Git; only empty .gitkeep files are tracked)
│   ├── raw/kepler/         # Untouched downloaded Kepler .fits files (<target_id>/<file>.fits)
│   ├── raw/tess/           # Untouched downloaded TESS .fits files (<target_id>/<file>.fits)
│   ├── interim/            # Filtered catalog CSVs (full labeled + balanced 200+200 pilot sample)
│   ├── processed/          # Cleaned and normalized light-curve arrays (.npz + provenance JSON)
│   ├── features/           # Exported XGBoost feature tables (CSV, Parquet, .npy)
│   ├── metadata/           # Mapping reports, target metadata, and validation plots/reports
│   └── manifests/          # Persistent download manifests and SHA-256 hashes
├── logs/                   # Rotating log files (pipeline.log)
├── notebooks/              # Jupyter notebooks for exploration and visualization
├── scripts/                # CLI scripts (download, update_dataset, preprocess, validate, generate_features, export_dataset)
├── src/exoplanet_pipeline/ # Core Python package
├── tests/                  # Offline unit tests (pytest)
├── pyproject.toml          # Package metadata and dependencies
└── requirements.txt        # Python dependencies
```

---

## Prerequisites

- **Windows 10 / 11** with **PowerShell**
- **Python 3.11+**
- **Git for Windows**
- **Input catalog file:** Place `cumulative_2026.11.28_23.06.50.csv` one folder above `exoplanet-pipeline` (or pass its full path to `--input` in Step 1).

---

## Installation & Environment Setup

Clone the repository onto your machine:

```powershell
git clone https://github.com/RUTHVIKMATURU/Cross-Exoplanet-detection.git exoplanet-pipeline
```

Open the project directory:

```powershell
cd exoplanet-pipeline
```

Allow PowerShell to activate local virtual environments (run once per Windows user if activation is blocked):

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Create a Python virtual environment named `.venv`:

```powershell
python -m venv .venv
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Upgrade `pip` inside the virtual environment:

```powershell
python -m pip install --upgrade pip
```

Install all required dependencies:

```powershell
pip install -r requirements.txt
```

Install `exoplanet-pipeline` in editable mode:

```powershell
pip install --no-deps -e .
```

Verify that YAML configs load properly:

```powershell
python -m exoplanet_pipeline.config
```

Run the offline test suite to confirm everything works:

```powershell
pytest
```

---

## Step-by-Step Workflow

Always activate your virtual environment before running pipeline commands:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 1: Prepare the Catalogs (Full + 200/200 Sample)

Reads the raw NASA KOI CSV, checks target IDs, creates the full labeled list (`data/interim/kepler_full_labeled.csv`), and creates a balanced 200-planet + 200-non-planet pilot sample (`data/interim/kepler_sample_200pos_200neg.csv`):

```powershell
python -m exoplanet_pipeline.acquisition.dataset_ingestor --input "..\cumulative_2026.11.28_23.06.50.csv" --mission Kepler --sample-pos 200 --sample-neg 200
```

### Step 2: Download Light Curves

Start with the `200+200` pilot sample (`393` stars, ~`2.6 GB`) to validate your workflow quickly:

```powershell
python scripts/download.py --input data/interim/kepler_sample_200pos_200neg.csv --mission Kepler --workers 8
```

When ready for the full labeled dataset (`6,641` stars, ~`43 GB`), run the command below. It automatically skips any stars already downloaded in the pilot sample:

```powershell
python scripts/download.py --input data/interim/kepler_full_labeled.csv --mission Kepler --workers 8
```

**How to resume after stopping or switching PCs:** Checkpoints save every 5 targets. If a download is interrupted, simply run the same `download.py` command again—already-valid `.fits` files on disk are skipped automatically.

If any targets fail due to temporary network timeouts, retry only the failed ones:

```powershell
python scripts/update_dataset.py --mission Kepler --retry-failed
```

### Step 3: Clean & Preprocess Light Curves

Runs quality filtering, outlier removal, detrending, and flux normalization using `config/preprocessing.yaml`. Run on the pilot sample first:

```powershell
python scripts/preprocess.py --mission Kepler --input data/interim/kepler_sample_200pos_200neg.csv
```

Or run on the full catalog after downloading finishes:

```powershell
python scripts/preprocess.py --mission Kepler --input data/interim/kepler_full_labeled.csv
```

**Important for 1D-CNN and LSTM:** `config/preprocessing.yaml` sets `phase_folding.enabled: false` and `resampling.enabled: false` by default. Before preprocessing for 1D-CNN or LSTM sequence exports, set both `phase_folding.enabled` and `resampling.enabled` to `true` in `config/preprocessing.yaml` so every light curve is phase-folded and resampled to length `1024`.

### Step 4: Validate Data & Generate Reports

Checks data integrity and generates summary CSV/JSON reports plus diagnostic plots under `data/metadata/validation/`. Run on the pilot sample:

```powershell
python scripts/validate.py --mission Kepler --input data/interim/kepler_sample_200pos_200neg.csv
```

Or validate the full catalog:

```powershell
python scripts/validate.py --mission Kepler --input data/interim/kepler_full_labeled.csv
```

### Step 5: Export Model-Ready Datasets

Splits data by host star (`target_id`) into `train`, `val`, and `test` sets so no star appears in more than one split.

Export only **XGBoost** tabular features (`data/features/`, `.csv` + `.parquet` + `.npy`, automatically extracting 26 non-leaking features without needing `generate_features.py`):

```powershell
python scripts/export_dataset.py --mission Kepler --model xgboost --seed 42
```

Or export **1D-CNN**, **LSTM**, and **XGBoost** datasets together in one run:

```powershell
python scripts/export_dataset.py --mission Kepler --model all --seed 42
```

For cross-mission evaluation on **TESS** (all TESS targets are placed into `target_test`), run after downloading and preprocessing TESS data:

```powershell
python scripts/export_dataset.py --mission TESS --model all
```

---

## Moving Downloaded Data to Another Windows PC

Large `.fits` files and `.zip` archives are ignored by Git and cannot be pushed to GitHub. To continue on another Windows PC (such as a college GPU machine):

On your current PC (from inside `exoplanet-pipeline`), pack the `data` folders into one zip file:

```powershell
tar.exe -a -cf ..\exoplanet_data_transfer.zip data\raw data\interim data\manifests data\metadata
```

Transfer `exoplanet_data_transfer.zip` via USB drive or cloud storage, complete the **Installation & Environment Setup** steps on the new PC, place the zip one folder above `exoplanet-pipeline`, and extract it from inside `exoplanet-pipeline`:

```powershell
tar.exe -xf ..\exoplanet_data_transfer.zip
```

Then run the `download.py` resume command from Step 2 to continue downloading only the remaining stars.

---

## Useful Checks

Check free disk space on drive `D:` before starting large downloads:

```powershell
Get-PSDrive D | Select-Object Name, @{N='FreeGB';E={[math]::Round($_.Free/1GB, 2)}}
```

Count downloaded target stars, `.fits` files, and total size in GB:

```powershell
$dirs=(Get-ChildItem data\raw\kepler -Directory -ErrorAction SilentlyContinue).Count; $fits=Get-ChildItem data\raw\kepler -Recurse -Filter *.fits -ErrorAction SilentlyContinue; Write-Host "TARGETS:$dirs FITS:$($fits.Count) SIZE_GB:$([math]::Round(($fits | Measure-Object Length -Sum).Sum/1GB, 3))"
```

View the latest pipeline log entries:

```powershell
Get-Content logs\pipeline.log -Tail 20
```

Pull the latest code updates from GitHub:

```powershell
git pull origin main
```

---

## GitHub Policy & Troubleshooting

- **What gets pushed:** Only code, YAML configs, notebooks, tests, and documentation (`src/`, `scripts/`, `config/`, `notebooks/`, `tests/`, `README.md`, `requirements.txt`, `pyproject.toml`, `.gitignore`).
- **What stays local:** `.venv/`, `data/`, `logs/*.log*`, `.fits`, `.parquet`, `.npy`, `.npz`, and `.zip`/`.tar` archives.
- **`ModuleNotFoundError: exoplanet_pipeline`:** Activate `.venv` and re-run `pip install --no-deps -e .` inside `exoplanet-pipeline`.
- **Slow downloads or network errors:** Check `logs/pipeline.log`, adjust `--workers`, or run `update_dataset.py --mission Kepler --retry-failed`.

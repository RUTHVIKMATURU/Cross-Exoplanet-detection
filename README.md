# Cross-Mission Exoplanet Detection Pipeline (`exoplanet-pipeline`)

A modular, reproducible Python data engineering and preprocessing framework for **Cross-Mission Exoplanet Detection using Machine Learning and Deep Learning** (**1D-CNN**, **LSTM**, and **XGBoost**).

- **Source domain (training):** NASA **Kepler** mission light curves
- **Target domain (out-of-distribution evaluation):** NASA **TESS** mission light curves
- **Core objective:** Build leakage-free, raw-preserving, configuration-driven light-curve datasets from NASA MAST so models trained on Kepler can be rigorously evaluated on TESS despite differences in cadence, noise profiles, and SNR.

---

## 1. Main Components & Core Safeguards ("What Are the Main Things")

| Component | Location | Why It Matters |
| :--- | :--- | :--- |
| **YAML Configuration** | [config/](file:///d:/Major%20Project/Dataset_Creation_Training/exoplanet-pipeline/config) | All paths, column aliases, label rules, MAST settings, and preprocessing parameters live in YAML (`settings.yaml`, `download.yaml`, `preprocessing.yaml`)—no hardcoded paths or magic numbers. |
| **Target ID Separation** | [target_mapper.py](file:///d:/Major%20Project/Dataset_Creation_Training/exoplanet-pipeline/src/exoplanet_pipeline/acquisition/target_mapper.py) | Strictly distinguishes `planet_id` / `koi_id` (e.g., `K00752.01`), `kepler_name` (e.g., `Kepler-227 b`), `kic_id` (e.g., `10797460`), and `tic_id`. Never treats a KOI/planet string as a star ID; supports NASA Exoplanet Archive fallback and logs unresolved targets. |
| **Flexible Ingestion & Pilot Sampling** | [dataset_ingestor.py](file:///d:/Major%20Project/Dataset_Creation_Training/exoplanet-pipeline/src/exoplanet_pipeline/acquisition/dataset_ingestor.py) | Reads NASA Exoplanet Archive CSVs (handling `#` comment headers) and Excel files, maps columns via aliases, converts `koi_duration` from hours to days, flags multi-planet/mixed-label stars, and generates balanced star-disjoint samples (e.g., `200` planets + `200` non-planets). |
| **Raw-Preserving MAST Downloader** | [mast_client.py](file:///d:/Major%20Project/Dataset_Creation_Training/exoplanet-pipeline/src/exoplanet_pipeline/acquisition/mast_client.py), [lightcurve_downloader.py](file:///d:/Major%20Project/Dataset_Creation_Training/exoplanet-pipeline/src/exoplanet_pipeline/acquisition/lightcurve_downloader.py) | Queries NASA MAST via `lightkurve`, retries with exponential backoff, verifies FITS headers/cadences via `astropy.io.fits`, and saves **untouched original FITS bytes** per target & quarter/sector. |
| **Incremental Manifest & Registry** | [manifest.py](file:///d:/Major%20Project/Dataset_Creation_Training/exoplanet-pipeline/src/exoplanet_pipeline/storage/manifest.py), [metadata_store.py](file:///d:/Major%20Project/Dataset_Creation_Training/exoplanet-pipeline/src/exoplanet_pipeline/storage/metadata_store.py), [dataset_registry.py](file:///d:/Major%20Project/Dataset_Creation_Training/exoplanet-pipeline/src/exoplanet_pipeline/storage/dataset_registry.py) | Tracks SHA-256 hashes, observation IDs, cadence counts, and failures. Re-running `download.py` or `update_dataset.py` skips valid existing files, downloads only missing/corrupt products, detects duplicates, and supports `--retry-failed`, `--force`, `--target-id`, and `--dry-run`. |
| **Leakage Prevention Rules** | [settings.yaml](file:///d:/Major%20Project/Dataset_Creation_Training/exoplanet-pipeline/config/settings.yaml) | Train/val/test splits are grouped by host star (`target_id` / `kic_id`), Kepler and TESS are never mixed in training, and catalog-only leakage fields (`koi_depth`, `koi_model_snr`, `koi_fpflag_*`) are excluded from inference features. |

---

## 2. Dataset Locations & Directory Layout

### External Input Catalog (Parent Folder)
Your downloaded NASA Exoplanet Archive KOI cumulative table is located one level above `exoplanet-pipeline/`:
- `..\cumulative_2026.11.28_23.06.50.csv` (`9,564` KOI rows, `8,214` unique `kepid` stars)
  - `CONFIRMED`: `2,748`
  - `FALSE POSITIVE`: `4,839`
  - `CANDIDATE`: `1,977` (preserved in metadata, excluded from binary training labels by default)

### Pipeline Data Directories (`exoplanet-pipeline/data/`)

| Directory | Contents (Not Pushed to GitHub) |
| :--- | :--- |
| `data/raw/kepler/` & `data/raw/tess/` | Untouched original `.fits` files organized as `<target_id>/<product_filename>.fits` |
| `data/interim/` | Generated full & pilot sample catalogs ready for download:<br>• `data/interim/kepler_full_labeled.csv` (`7,587` binary-labeled KOIs)<br>• `data/interim/kepler_sample_200pos_200neg.csv` (`400` KOIs: `200` `CONFIRMED` + `200` `FALSE POSITIVE` across `393` star-disjoint `kepid`s) |
| `data/metadata/` | Ingestion & mapping audit reports (`kepler_full_mapping_report.csv`, `kepler_full_unresolved_targets.csv`, `kepler_full_ingestion_summary.json`, `kepler_sample_200pos_200neg_summary.json`), target metadata (`kepler_targets_metadata.csv`), and run config snapshots (`runs/`) |
| `data/manifests/` | Persistent download manifest (`kepler_manifest.csv`), run summaries (`*_summary.json`), and `dataset_registry.json` |
| `data/processed/{kepler,tess}/` | Preprocessed light curves (Phase 5+) |
| `data/features/` | Extracted XGBoost feature matrices in CSV/Parquet (Phase 7+) |
| `logs/` | Rotating UTF-8 execution logs (`pipeline.log`) |

---

## 3. Complete Windows Setup Guide (Laptop & College GPU PC)

### Prerequisites
- **Windows 10 / 11** with **PowerShell**
- **Python 3.11+** (verified on Python `3.13.17`)
- **Git for Windows** (verified `git 2.51.0`)

### Option A: Fresh Setup on College Windows GPU PC (Via Remote Desktop)
Because full Kepler `.fits` light curves take tens of GB (`~42–44 GB`), **download the full dataset directly on the Windows GPU PC** (or transfer your existing `data/` zip via USB / Google Drive / OneDrive) instead of transferring gigabytes over Remote Desktop clipboard:

```powershell
# 1. Clone the repository
git clone https://github.com/RUTHVIKMATURU/Cross-Exoplanet-detection.git exoplanet-pipeline
cd exoplanet-pipeline

# 2. Place cumulative_2026.11.28_23.06.50.csv one folder above exoplanet-pipeline\
#    (or pass its path directly to dataset_ingestor --input <path>)

# 3. Allow PowerShell script activation (run once if Activate.ps1 is blocked)
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# 4. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 5. Install dependencies & editable package
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps -e .

# 6. Verify config & offline tests, then generate interim catalogs (full + 200/200 sample)
python -m exoplanet_pipeline.config
pytest
python -m exoplanet_pipeline.acquisition.dataset_ingestor --input "..\cumulative_2026.11.28_23.06.50.csv" --mission Kepler --sample-pos 200 --sample-neg 200
```

### Option B: Existing Local Windows Laptop Setup
```powershell
cd "d:\Major Project\Dataset_Creation_Training\exoplanet-pipeline"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
> If PowerShell blocks script execution, run once:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps -e .
python -m exoplanet_pipeline.config
pytest
```

---

## 4. Common Commands

### A. Ingest Catalog & Generate Full + 200/200 Sample Datasets
```powershell
python -m exoplanet_pipeline.acquisition.dataset_ingestor `
  --input "..\cumulative_2026.11.28_23.06.50.csv" `
  --mission Kepler `
  --sample-pos 200 `
  --sample-neg 200
```

### B. Preview (`--dry-run`) and Download Light Curves from NASA MAST
```powershell
# Preview what will be downloaded for the 200+200 pilot sample
python scripts/download.py --input data/interim/kepler_sample_200pos_200neg.csv --mission Kepler --dry-run

# Fast smoke test: 5 targets and only quarters 1 & 2
python scripts/download.py --input data/interim/kepler_sample_200pos_200neg.csv --mission Kepler --limit 5 --quarters 1 2

# Download all quarters for the 200+200 sample (fast STScI HTTP + 6 concurrent workers by default)
python scripts/download.py --input data/interim/kepler_sample_200pos_200neg.csv --mission Kepler

# (On GPU machine) Download the full 7,587-KOI dataset (fast-skips completed stars; raise --workers 8 on fast campus internet)
python scripts/download.py --input data/interim/kepler_full_labeled.csv --mission Kepler --workers 8
```

### C. Incremental Dataset Updates, Resuming & Failure Retries
Downloads checkpoint `data/manifests/kepler_manifest.csv` and `data/metadata/kepler_targets_metadata.csv` every `5` targets (and on exit). If a download stops or is interrupted, **run the exact same `download.py` command again**—it automatically skips/adopts valid `.fits` files already on disk:
```powershell
# Resume 200+200 sample download from the last checkpoint
python scripts/download.py --input data/interim/kepler_sample_200pos_200neg.csv --mission Kepler

# Resume full 7,587-KOI download from the last checkpoint (also skips completed 200+200 targets)
python scripts/download.py --input data/interim/kepler_full_labeled.csv --mission Kepler

# Retry only failed targets/files from previous runs
python scripts/update_dataset.py --mission Kepler --retry-failed

# Force re-download for one specific target star
python scripts/update_dataset.py --mission Kepler --target-id 10797460 --force
```

### C2. Moving Partially Downloaded Data to Another Windows / GPU PC
Do **not** push `data/` or `.zip` files to GitHub (`10,000+` binary `.fits` files exceed GitHub limits). Instead, archive `data\` with Windows `tar.exe`, transfer via **USB drive** or **Google Drive / OneDrive**, extract into the cloned repo on the Windows GPU PC, and resume:

```powershell
# On source Windows PC (from inside exoplanet-pipeline\): create zip of downloaded data + manifests
tar.exe -a -cf ..\exoplanet_data_transfer.zip data\raw data\interim data\manifests data\metadata

# On destination Windows GPU PC (after Option A setup, from inside exoplanet-pipeline\): extract & resume
tar.exe -xf ..\exoplanet_data_transfer.zip
python scripts/download.py --input data/interim/kepler_full_labeled.csv --mission Kepler
```

### D. Preprocess Downloaded Light Curves (YAML-Driven)
```powershell
python scripts/preprocess.py --mission Kepler --input data/interim/kepler_sample_200pos_200neg.csv
```

### E. Validate Datasets & Generate Quality Reports + Plots
```powershell
python scripts/validate.py --mission Kepler --input data/interim/kepler_sample_200pos_200neg.csv --verify-fits
```

### F. Extract Non-Leaking Tabular Features (XGBoost)
```powershell
python scripts/generate_features.py --mission Kepler
```

### G. Export Model-Ready Datasets (1D-CNN, LSTM, XGBoost)
```powershell
# Source domain (Kepler): target_id-grouped train / val / test splits
# (For 1D-CNN/LSTM on full-quarter curves, set phase_folding.enabled: true and resampling.enabled: true in config/preprocessing.yaml before running preprocess.py)
python scripts/export_dataset.py --mission Kepler --model cnn
python scripts/export_dataset.py --mission Kepler --model lstm
python scripts/export_dataset.py --mission Kepler --model xgboost
python scripts/export_dataset.py --mission Kepler --model all --seed 42

# Target domain (TESS): strictly assigned to split='target_test' for out-of-distribution evaluation
python scripts/export_dataset.py --mission TESS --model all
```

### H. Check Free Space, Download Progress, Tests & GitHub Exclusions (PowerShell)
```powershell
# Check free disk space on drive D: (or change D to C)
Get-PSDrive D | Select-Object Name, @{N='FreeGB';E={[math]::Round($_.Free/1GB, 2)}}

# Check downloaded target stars, FITS file count, and total size (GB)
$dirs=(Get-ChildItem data\raw\kepler -Directory -ErrorAction SilentlyContinue).Count; $fits=Get-ChildItem data\raw\kepler -Recurse -Filter *.fits -ErrorAction SilentlyContinue; Write-Host "TARGETS:$dirs FITS:$($fits.Count) SIZE_GB:$([math]::Round(($fits | Measure-Object Length -Sum).Sum/1GB, 3))"

# View latest pipeline log lines
Get-Content logs\pipeline.log -Tail 20

# Run full offline test suite (44 tests)
pytest -v

# Verify data/, logs/, archives, and .venv/ are ignored by Git and check GitHub sync
git status
git ls-files data/ logs/ .venv/
git rev-list --left-right --count origin/main...main
```

### End-to-End Quick Start Order
1. **Setup:** Create `.venv`, install `requirements.txt`, and install editable package (`pip install --no-deps -e .`).
2. **Ingest (`dataset_ingestor.py`):** Build `kepler_full_labeled.csv` + `kepler_sample_200pos_200neg.csv`.
3. **Download (`scripts/download.py`):** Preview with `--dry-run`, smoke-test with `--limit 5`, then run full sample/catalog (resume anytime by re-running the same command; retry failures with `scripts/update_dataset.py --retry-failed`).
4. **Preprocess (`scripts/preprocess.py`):** Clean, detrend, normalize, and optionally phase-fold/resample.
5. **Validate (`scripts/validate.py`):** Verify FITS integrity, quality metrics, and diagnostic plots.
6. **Features & Export (`scripts/generate_features.py`, `scripts/export_dataset.py`):** Generate 26 non-leaking features and export target-disjoint splits for **1D-CNN**, **LSTM**, and **XGBoost** (`Kepler` → train/val/test, `TESS` → `target_test`).

---

## 5. GitHub Sharing Policy (What Is Pushed vs. Ignored)

The repository [`.gitignore`](file:///d:/Major%20Project/Dataset_Creation_Training/exoplanet-pipeline/.gitignore) ensures large datasets, local environments, and logs are **never pushed to GitHub**, while preserving the empty folder layout via `.gitkeep` files:

- **Shared on GitHub:** `src/`, `scripts/`, `tests/`, `config/`, `notebooks/`, `README.md`, `requirements.txt`, `pyproject.toml`, `.gitignore`, and `.gitkeep` folder placeholders.
- **Ignored (kept local only):** `.venv/`, `data/raw/`, `data/interim/`, `data/processed/`, `data/features/`, `data/metadata/`, `data/manifests/`, `logs/*.log*`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, `*.fits`, `*.parquet`, `*.npy`, `*.npz`, `*.zip`, `*.tar`, `*.tar.gz`, `*.7z`.

### How to Pull & Push Code Updates on GitHub
```powershell
cd "d:\Major Project\Dataset_Creation_Training\exoplanet-pipeline"

# Pull latest code on another/GPU machine
git pull origin main

# Verify data/ and .venv/ are excluded, then push code changes
git status
git ls-files data/ logs/ .venv/
git add .
git commit -m "Describe your update"
git push origin main
```

---

## 6. Troubleshooting (Windows)

- **PowerShell `Activate.ps1` blocked:** Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`.
- **`ModuleNotFoundError: exoplanet_pipeline`:** Activate `.venv` and run `pip install --no-deps -e .` from inside `exoplanet-pipeline/`.
- **Unicode errors in logs:** Rotating file logs explicitly write UTF-8 (`encoding="utf-8"`).
- **Full-quarter sequence export guard:** `config/preprocessing.yaml` sets `phase_folding.enabled: false` by default so un-folded ~90-day Kepler quarters aren't blindly crushed to 2048 steps. Enable `phase_folding.enabled: true` (and `resampling.enabled: true`) before exporting phase-folded CNN/LSTM sequences.
- **Large download caution:** Downloading all Kepler quarters for all `8,214` stars in the full catalog requires tens of GB and many hours. Always validate your pipeline on `data/interim/kepler_sample_200pos_200neg.csv` first.

---

## 7. Development Roadmap

- [x] **Phase 1:** Project structure, YAML configurations, typed config validation, run snapshots, rotating logging, packaging (`pyproject.toml`, `requirements.txt`), and tests.
- [x] **Phase 2:** Dataset ingestion & target ID mapping (`target_mapper.py`, `dataset_ingestor.py`, mapping & unresolved-target reports, full + 200/200 sample preparation).
- [x] **Phase 3:** Lightkurve & NASA MAST download manager (`mast_client.py`, `lightcurve_downloader.py`, `download_manager.py`, `scripts/download.py`).
- [x] **Phase 4:** Persistent manifest, caching, duplicate detection, and incremental updates (`manifest.py`, `metadata_store.py`, `dataset_registry.py`, `scripts/update_dataset.py`).
- [x] **Phase 5:** Independent preprocessing modules (`lightcurve_data.py`, `quality_filter.py`, `missing_values.py`, `outlier_removal.py`, `detrending.py`, `normalization.py`, `phase_folding.py`, `resampling.py`, `pipeline.py`, `scripts/preprocess.py`).
- [x] **Phase 6:** Data validation, quality reports, and diagnostic visualizations (`data_validator.py`, `quality_report.py`, `lightcurve_plotter.py`, `scripts/validate.py`).
- [x] **Phase 7:** Feature extraction & CNN/LSTM/XGBoost exports with target-grouped splits (`feature_extractor.py`, `metadata_exporter.py`, `sequence_exporter.py`, `feature_exporter.py`, `scripts/generate_features.py`, `scripts/export_dataset.py`).
- [x] **Phase 8:** Full offline synthetic test suite (`44` tests) and populated interactive notebooks (`notebooks/01`–`04`).

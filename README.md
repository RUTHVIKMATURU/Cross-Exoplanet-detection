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

## 3. Complete Windows Setup Guide

### Prerequisites
- **Python 3.11+** (verified on Python `3.13.17`)
- **Git** (verified `git 2.51.0`)

### Step 1: Open PowerShell in the Project Folder
```powershell
cd "d:\Major Project\Dataset_Creation_Training\exoplanet-pipeline"
```

### Step 2: Create and Activate the Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
> If PowerShell blocks script execution, run once:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

### Step 3: Install Dependencies & Editable Package
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps -e .
```

### Step 4: Verify Setup & Run Offline Tests
```powershell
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

# Test with 5 targets first
python scripts/download.py --input data/interim/kepler_sample_200pos_200neg.csv --mission Kepler --limit 5

# Download the full 200+200 sample (automatically skips the 5 already-downloaded targets)
python scripts/download.py --input data/interim/kepler_sample_200pos_200neg.csv --mission Kepler
```

### C. Incremental Dataset Updates & Failure Retries
```powershell
python scripts/update_dataset.py --mission Kepler --retry-failed
python scripts/update_dataset.py --mission Kepler --target-id 10797460 --force
```

### D. Preprocess Downloaded Light Curves (YAML-Driven)
```powershell
python scripts/preprocess.py --mission Kepler --input data/interim/kepler_sample_200pos_200neg.csv
```

### E. Validate Datasets & Generate Quality Reports + Plots
```powershell
python scripts/validate.py --mission Kepler --input data/interim/kepler_sample_200pos_200neg.csv --verify-fits
```

---

## 5. GitHub Sharing Policy (What Is Pushed vs. Ignored)

The repository [`.gitignore`](file:///d:/Major%20Project/Dataset_Creation_Training/exoplanet-pipeline/.gitignore) ensures large datasets, local environments, and logs are **never pushed to GitHub**, while preserving the empty folder layout via `.gitkeep` files:

- **Shared on GitHub:** `src/`, `scripts/`, `tests/`, `config/`, `notebooks/`, `README.md`, `requirements.txt`, `pyproject.toml`, `.gitignore`, and `.gitkeep` folder placeholders.
- **Ignored (kept local only):** `.venv/`, `data/raw/`, `data/interim/`, `data/processed/`, `data/features/`, `data/metadata/`, `data/manifests/`, `logs/*.log*`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, `*.fits`, `*.parquet`.

### How to Push to GitHub
```powershell
cd "d:\Major Project\Dataset_Creation_Training\exoplanet-pipeline"
git status
git add .
git commit -m "Initialize exoplanet-pipeline (Phases 1-4: config, ingestion, MAST acquisition, manifests)"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
git push -u origin main
```

---

## 6. Troubleshooting (Windows)

- **PowerShell `Activate.ps1` blocked:** Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`.
- **`ModuleNotFoundError: exoplanet_pipeline`:** Activate `.venv` and run `pip install --no-deps -e .` from inside `exoplanet-pipeline/`.
- **Unicode errors in logs:** Rotating file logs explicitly write UTF-8 (`encoding="utf-8"`).
- **Large download caution:** Downloading all Kepler quarters for all `8,214` stars in the full catalog requires tens of GB and many hours. Always validate your pipeline on `data/interim/kepler_sample_200pos_200neg.csv` first.

---

## 7. Development Roadmap

- [x] **Phase 1:** Project structure, YAML configurations, typed config validation, run snapshots, rotating logging, packaging (`pyproject.toml`, `requirements.txt`), and tests.
- [x] **Phase 2:** Dataset ingestion & target ID mapping (`target_mapper.py`, `dataset_ingestor.py`, mapping & unresolved-target reports, full + 200/200 sample preparation).
- [x] **Phase 3:** Lightkurve & NASA MAST download manager (`mast_client.py`, `lightcurve_downloader.py`, `download_manager.py`, `scripts/download.py`).
- [x] **Phase 4:** Persistent manifest, caching, duplicate detection, and incremental updates (`manifest.py`, `metadata_store.py`, `dataset_registry.py`, `scripts/update_dataset.py`).
- [x] **Phase 5:** Independent preprocessing modules (`lightcurve_data.py`, `quality_filter.py`, `missing_values.py`, `outlier_removal.py`, `detrending.py`, `normalization.py`, `phase_folding.py`, `resampling.py`, `pipeline.py`, `scripts/preprocess.py`).
- [x] **Phase 6:** Data validation, quality reports, and diagnostic visualizations (`data_validator.py`, `quality_report.py`, `lightcurve_plotter.py`, `scripts/validate.py`).
- [ ] **Phase 7:** Feature extraction & CNN/LSTM/XGBoost exports with target-grouped splits (`scripts/generate_features.py`, `scripts/export_dataset.py`).
- [ ] **Phase 8:** Full offline synthetic test suite and interactive notebooks.

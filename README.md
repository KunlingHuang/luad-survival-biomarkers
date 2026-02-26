# TCGA LUAD Survival Biomarkers

Scaffold for exploring survival biomarkers in TCGA LUAD using UCSC Xena datasets.

## Repository Structure
- `src/` core library code
- `notebooks/` exploratory and analysis notebooks
- `scripts/` runnable utilities (download, preprocessing)
- `configs/` dataset and run configuration
- `reports/` figures and writeups
- `results/` outputs (models, tables, figures)
- `data/` raw and intermediate datasets

## Quickstart (uv)
### Day 1
1. Create the uv environment: `uv venv`.
1. Install dependencies: `uv sync`.
1. Validate the download script runs.
1. Inspect the survival table and expression matrix shapes.

### Day 2
1. Define survival endpoints and censoring rules.
1. Clean and align sample IDs between survival and expression data.
1. Save a merged modeling table to `results/`.

### Day 3
1. Baseline survival model (CoxPH).
1. Feature selection and cross-validation.
1. Draft initial report in `reports/`.

## Data Sources (UCSC Xena)
- LUAD survival: `LUAD_survival.txt`
- LUAD RNA-seq: `HiSeqV2.gz`
- LUAD clinical matrix: `LUAD_clinicalMatrix`

## Usage
```bash
uv run python scripts/download_xena.py --preview-rows 5
```

Downloads land in `data/raw/` by default.

## Configuration
- Xena dataset URLs live in `configs/xena_datasets.yml`.

# TCGA LUAD Survival Biomarkers

Identifying lung adenocarcinoma (LUAD) cancer biomarkers for overall survival and progression-free survival.

## Raw data
- Survival data: [TCGA LUAD lung cancer survival data](https://xenabrowser.net/datapages/?dataset=survival%2FLUAD_survival.txt&host=https%3A%2F%2Ftcga.xenahubs.net&removeHub=https%3A%2F%2Fxena.treehouse.gi.ucsc.edu%3A443) from 519 patients, downloaded and saved as `data/raw/LUAD_survival.txt`

- Clinical data: [clinical data](https://xenabrowser.net/datapages/?dataset=TCGA.LUAD.sampleMap%2FLUAD_clinicalMatrix&host=https%3A%2F%2Ftcga.xenahubs.net&removeHub=https%3A%2F%2Fxena.treehouse.gi.ucsc.edu%3A443) from 584 patients, saved as `data/raw/LUAD_clinicalMatrix`

- RNA-seq data: [gene expression data](https://xenabrowser.net/datapages/?dataset=TCGA.LUAD.sampleMap%2FHiSeqV2&host=https%3A%2F%2Ftcga.xenahubs.net&removeHub=https%3A%2F%2Fxena.treehouse.gi.ucsc.edu%3A443) contains log2(x+1) transformed RSEM normalized count from 515 patients, saved as `data/raw/HiSeqV2.gz`

## Repository Structure
- `src/` core library code
- `notebooks/` exploratory and analysis notebooks
- `scripts/` runnable utilities (download, preprocessing)
- `configs/` dataset and run configuration
- `reports/` figures and writeups
- `results/` outputs (models, tables, figures)
- `data/` raw and intermediate datasets



## Usage

### Step 0: Set up virtual environment

Create a project virtual environment `.venv` for this project.
```bash
# Create project virtual environment with uv
uv venv

# Activate it
source .venv/bin/activate

# Install dependencies from lockfile/project config
uv sync

# Quick check
python --version
uv pip list
```

### Step 1: Raw data download

Download the TCGA LUAD patient survival, gene expression, and clinical information. Download lands at `data/raw`

```bash
uv run python scripts/download_xena.py
```

### Step 2: quality control (QC) details

We limit the analysis to patients with LUAD as primary tumor and remove duplicates in our tables. For gene expression data, we rigorously remove samples with high missingness rate or outliers, and genes with low expression variance.

Run 

```bash
uv run python scripts/run_qc_pipeline.py \
    --surv-path data/raw/LUAD_survival.txt \
    --clin-path data/raw/LUAD_clinicalMatrix \
    --expr-path data/raw/HiSeqV2.gz \
    --out-processed data/processed \
    --out-qc results/qc \
    --out-fig fig/qc
```

#### Step 2-1: Survival data QC

We checked for duplicates and inconsistency in the table. 519 unique patients with overall survival and progression-free survival as endpoints passed the QC, the table is saved as `data/processed/qc_surv_sample_no_dup.parquet`

#### Step 2-2: Clinical data QC

584 unique patients with 149 clinical information columns.

#### Step 2-3: Gene expression data QC

The raw expression table consists of 515 patients with their expression data of 20,530 genes from their tumor. We follow the criterion:

1. Sample-level QC
- Remove outlier samples if the missingness rate, total expression, median expression, IQR, or `pct_above_1` is outside the 1st-99th percentile.
- Remove outlier samples if any of the absolute value of the robust Z score > 4. Robust Z score (rz) is defined as 0.6745 * (x - median) / MAD, where MAD = median(abs(x - median)). The rz scores are calculated based on missingness rate, total expression, median expression, IQR, and `pct_above_1` (fraction of genes with expression value > 1 on log2(x+1) scale).
- This threshold-based expression detection idea is consistent with RNA-seq QC practices such as detectable transcript metrics (DeLuca et al., RNA-SeQC, 2012: https://pmc.ncbi.nlm.nih.gov/articles/PMC3356847/).

494 patients passed the QC

2. Gene-level QC (based on 494 samples): 
- remove genes with missingness rate across samples > 0.10
- remove genes with variance across samples < 1e-6

20,187 genes passed the QC.

#### Step 2-4: Merging the table

A combined table with survival, clinical, and log2-transformed RSEM values for 20,187 gene expression features from 494 patients was saved as `data/processed/analysis_merged.parquet`. The final table contains 494 rows and 20,340 columns, which includes sample ID, patient ID, survival columns `OS`, `OS.time`, `PFI`, `PFI.time`, 147 clinical columns, and 20,187 gene expression columns.

# Run tests

```bash
uv sync
.venv/bin/python -m pytest -v
```

## Configuration
- Xena dataset URLs live in `configs/xena_datasets.yml`.

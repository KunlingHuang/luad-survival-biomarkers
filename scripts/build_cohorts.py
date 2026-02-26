from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

# Expression QC utilities
from src.qc_expression import (
    ExpressionQCConfig,
    compute_sample_qc_metrics,
    plot_sample_qc,
    flag_sample_outliers,
    remove_outlier_samples,
    gene_filtering,
    pca_sanity,
)

RAW = Path("data/raw")
OUT = Path("data/processed")
QC = Path("results/qc")

SURV_FILE = RAW / "LUAD_survival.txt"
CLIN_FILE = RAW / "LUAD_clinicalMatrix"
EXPR_FILE = RAW / "HiSeqV2.gz"


def tcga_patient_id(sample: str) -> str:
    # TCGA patient barcode is first 12 chars: TCGA-XX-YYYY
    return sample[:12]


def tcga_sample_type(sample: str) -> str | None:
    # TCGA sample type is the first 2 digits of the 4th dash-separated field, usually "01" for primary tumor
    # Example: TCGA-XX-YYYY-01A-...
    parts = sample.split("-")
    if len(parts) < 4:
        return None
    return parts[3][:2]


def _read_tsv_auto_gzip(path: Path) -> pd.DataFrame:
    """
    Some downloads may be saved with a .gz suffix but not actually gzipped.
    Detect gzip via magic bytes (1f 8b). Read accordingly.
    """
    with open(path, "rb") as f:
        magic = f.read(2)
    is_gzip = magic == b"\x1f\x8b"
    return pd.read_csv(path, sep="\t", compression="gzip" if is_gzip else None)


def load_survival() -> pd.DataFrame:
    df = _read_tsv_auto_gzip(SURV_FILE)

    # normalize sample column name
    if "sample" not in df.columns:
        df = df.rename(columns={df.columns[0]: "sample"})

    df["patient_id"] = df["sample"].map(tcga_patient_id)
    df["sample_type"] = df["sample"].map(tcga_sample_type)
    return df


def load_clinical() -> pd.DataFrame:
    # Xena clinicalMatrix is tab-delimited; first column is typically sample ID
    df = pd.read_csv(CLIN_FILE, sep="\t")

    if "sample" in df.columns:
        sample_col = "sample"
    else:
        sample_col = df.columns[0]
    df = df.rename(columns={sample_col: "sample"})

    df["patient_id"] = df["sample"].map(tcga_patient_id)
    df["sample_type"] = df["sample"].map(tcga_sample_type)
    return df


def load_expression(qc_cfg: ExpressionQCConfig | None = None) -> pd.DataFrame:
    """
    Load Xena HiSeqV2 expression (genes x samples), transpose to samples x genes,
    attach TCGA identifiers, coerce numeric dtypes, then run QC steps 2.5B–E:

      2.5B Sample-level QC metrics + plots + outlier removal
      2.5C Gene-level QC/filtering + keep top N by variance
      2.5D Scaling decision: NO re-log, NO z-scoring here (leakage-safe)
      2.5E PCA sanity on QC'ed expression (diagnostic)

    Deliverables (written to results/qc/ and data/processed/):
      - results/qc/sample_qc_metrics.csv
      - results/qc/sample_qc_flagged.csv
      - results/qc/removed_samples.csv
      - results/qc/sample_qc_outlier_report.json
      - results/qc/sample_qc_hist_*.png
      - results/qc/sample_qc_boxplots.png
      - results/qc/gene_qc_report.json
      - results/qc/gene_variance_table.csv
      - data/processed/expression_filtered_full.parquet
      - data/processed/expression_filtered_topN.parquet
      - results/qc/expression_pca_scores.csv
      - results/qc/expression_pca_report.json

    Returns:
      - expr_topN: samples x (topN variance genes) + id columns
    """
    QC.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    qc_cfg = qc_cfg or ExpressionQCConfig()

    # ---- Load & reshape ----
    # HiSeqV2.gz is genes x samples (gene in first col), tab-separated, gzip-compressed
    expr = pd.read_csv(EXPR_FILE, sep="\t", compression="gzip")
    gene_col = expr.columns[0]
    expr = expr.rename(columns={gene_col: "gene"}).set_index("gene")

    # transpose to samples x genes
    expr_t = expr.T
    expr_t.index.name = "sample"
    expr_t.reset_index(inplace=True)

    # attach identifiers
    expr_t["patient_id"] = expr_t["sample"].map(tcga_patient_id)
    expr_t["sample_type"] = expr_t["sample"].map(tcga_sample_type)

    # coerce gene columns to numeric
    gene_cols = [c for c in expr_t.columns if c not in ("sample", "patient_id", "sample_type")]
    expr_t[gene_cols] = expr_t[gene_cols].apply(pd.to_numeric, errors="coerce")

    # ---- 2.5B Sample-level QC metrics ----
    print("2.5B: computing sample-level QC metrics + plots + outlier flags...")
    sample_metrics = compute_sample_qc_metrics(expr_t, qc_cfg)
    plot_sample_qc(sample_metrics, QC)

    flagged, out_report = flag_sample_outliers(sample_metrics, qc_cfg)
    expr_no_outliers, removed = remove_outlier_samples(expr_t, flagged)

    sample_metrics.to_csv(QC / "sample_qc_metrics.csv", index=False)
    flagged.to_csv(QC / "sample_qc_flagged.csv", index=False)
    removed.to_csv(QC / "removed_samples.csv", index=False)
    (QC / "sample_qc_outlier_report.json").write_text(json.dumps(out_report, indent=2))

    print(
        f"Sample outliers removed: {removed.shape[0]} / {expr_t.shape[0]} "
        f"(kept {expr_no_outliers.shape[0]} samples)"
    )

    # ---- 2.5C Gene-level QC/filtering ----
    print("2.5C: gene-level filtering (missingness/variance) + keep top N by variance...")
    expr_full, gene_report, expr_topN, var_table = gene_filtering(expr_no_outliers, qc_cfg)

    (QC / "gene_qc_report.json").write_text(json.dumps(gene_report, indent=2))
    var_table.to_csv(QC / "gene_variance_table.csv", index=False)

    # Save filtered matrices:
    # - full filtered (missingness/variance only)
    # - topN for fast Day 2 modeling
    expr_full.to_parquet(OUT / "expression_filtered_full.parquet", index=False)
    expr_topN.to_parquet(OUT / "expression_filtered_topN.parquet", index=False)

    print(
        f"Genes: {gene_report['genes_before']} -> {gene_report['genes_after_missing_var']} "
        f"(full filtered), topN={gene_report['genes_topN']}"
    )

    # ---- 2.5D Scaling decisions (leakage-safe) ----
    # NOTE: Xena HiSeqV2 values are typically already log2(x+1) RSEM.
    # Do not re-log. Do not z-score here.
    # Any standardization should be fit on TRAIN only in Day 2 modeling.

    # ---- 2.5E PCA sanity (diagnostic) ----
    print("2.5E: PCA sanity on QC'ed expression (diagnostic)...")
    pcs, pca_report = pca_sanity(expr_topN, qc_cfg)
    pcs.to_csv(QC / "expression_pca_scores.csv", index=False)
    (QC / "expression_pca_report.json").write_text(json.dumps(pca_report, indent=2))

    print(
        f"PCA explained variance (sum first {pca_report['pca_n_components']} PCs): "
        f"{pca_report['explained_variance_ratio_sum']:.3f}; "
        f"diagnostic outliers flagged: {pca_report['n_pca_outliers_flagged']}"
    )

    return expr_topN



def pick_one_primary_tumor(df: pd.DataFrame) -> pd.DataFrame:
    # Prefer primary tumor sample_type == "01"; then keep one sample per patient
    df = df.copy()
    df["is_primary"] = (df["sample_type"] == "01").astype(int)
    df = df.sort_values(["patient_id", "is_primary", "sample"], ascending=[True, False, True])
    df = df.drop_duplicates(subset=["patient_id"], keep="first")
    df = df.drop(columns=["is_primary"])
    return df


def endpoint_table(merged: pd.DataFrame, endpoint: str) -> pd.DataFrame:
    time_col = f"{endpoint}.time"
    event_col = endpoint

    required = ["sample", "patient_id", time_col, event_col]
    missing = [c for c in required if c not in merged.columns]
    if missing:
        raise ValueError(f"Missing required columns for {endpoint}: {missing}")

    df = merged.copy()
    df = df.dropna(subset=[time_col, event_col])

    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
    df[event_col] = pd.to_numeric(df[event_col], errors="coerce")
    df = df.dropna(subset=[time_col, event_col])

    df[event_col] = df[event_col].astype(int)
    df = df[df[time_col] >= 0].copy()

    df = df.rename(columns={time_col: "time", event_col: "event"})
    return df


def summarize(df: pd.DataFrame, name: str) -> dict:
    out = {
        "name": name,
        "n_patients": int(df["patient_id"].nunique()),
        "n_samples": int(df.shape[0]),
        "event_rate": float(df["event"].mean()) if df.shape[0] else float("nan"),
        "time_min": float(df["time"].min()) if df.shape[0] else float("nan"),
        "time_median": float(df["time"].median()) if df.shape[0] else float("nan"),
        "time_max": float(df["time"].max()) if df.shape[0] else float("nan"),
    }
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)

    print("Loading survival...")
    surv = load_survival()

    print("Loading clinical...")
    clin = load_clinical()

    print("Loading expression (this can take ~10-30s)...")
    # Expression QC now runs inside load_expression()
    expr = load_expression()

    print("Merging tables...")
    merged = surv.merge(clin, on=["sample", "patient_id", "sample_type"], how="left", suffixes=("", "_clin"))
    merged = merged.merge(expr, on=["sample", "patient_id", "sample_type"], how="inner", suffixes=("", "_expr"))

    before = merged.shape[0]
    merged = pick_one_primary_tumor(merged)
    after = merged.shape[0]
    print(f"Deduped to one sample/patient: {before} -> {after} rows")

    os_df = endpoint_table(merged, "OS")
    pfi_df = endpoint_table(merged, "PFI")

    os_path = OUT / "luad_os.parquet"
    pfi_path = OUT / "luad_pfi.parquet"
    os_df.to_parquet(os_path, index=False)
    pfi_df.to_parquet(pfi_path, index=False)

    summary = {
        "os": summarize(os_df, "OS"),
        "pfi": summarize(pfi_df, "PFI"),
        "columns_preview": {
            "survival_cols": surv.columns.tolist(),
            "clinical_cols_head50": clin.columns.tolist()[:50],
            "merged_cols_head80": merged.columns.tolist()[:80],
        },
        "notes": {
            "expression_qc_artifacts": [
                "results/qc/expression_basic.json",
                "results/qc/expression_duplicates.json",
                "results/qc/expression_missingness.json",
                "results/qc/expression_pca_report.json",
                "results/qc/expression_pca_scores.csv",
            ]
        },
    }
    (QC / "cohort_summary.json").write_text(json.dumps(summary, indent=2))

    print("Saved:")
    print(f"  {os_path}  ({os_df.shape[0]} rows, {os_df.shape[1]} cols)")
    print(f"  {pfi_path} ({pfi_df.shape[0]} rows, {pfi_df.shape[1]} cols)")
    print("QC summaries:")
    print("  results/qc/cohort_summary.json")
    print("  results/qc/expression_*.json and results/qc/expression_pca_scores.csv")


if __name__ == "__main__":
    main()

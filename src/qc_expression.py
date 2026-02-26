from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


@dataclass
class ExpressionQCConfig:
    # ---------- Sample-level QC ----------
    low_expr_threshold: float = 0.1          # "percent genes above low threshold"
    outlier_method: str = "percentile"       # {"percentile","robust_z"}
    percentile_lo: float = 0.01
    percentile_hi: float = 0.99
    robust_z_thresh: float = 4.0             # robust z-score threshold (MAD-based)

    # ---------- Gene-level QC/filtering ----------
    max_gene_missing_frac: float = 0.10      # drop genes missing in >10% samples
    min_gene_var: float = 1e-6               # drop near-constant genes
    keep_top_n_by_var: int = 5000            # keep top N genes by variance for Day 2

    # ---------- PCA sanity ----------
    pca_n_components: int = 10
    pca_genes_for_fit: int = 5000            # PCA uses top variance genes (speed + stability)
    pca_outlier_z: float = 5.0               # diagnostic-only, for "flagging"


ID_COLS = ("sample", "patient_id", "sample_type")


def _gene_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in ID_COLS]


def _mad(x: np.ndarray) -> float:
    # Median Absolute Deviation, robust scale estimator
    med = np.nanmedian(x)
    return np.nanmedian(np.abs(x - med))


def _robust_z(x: np.ndarray) -> np.ndarray:
    # robust z = (x - median) / (1.4826*MAD)
    med = np.nanmedian(x)
    mad = _mad(x)
    denom = 1.4826 * mad if mad > 0 else np.nan
    return (x - med) / (denom + 1e-12)


# --------------------------
# Sample-level QC
# --------------------------
def compute_sample_qc_metrics(expr_t: pd.DataFrame, cfg: ExpressionQCConfig) -> pd.DataFrame:
    """
    Computes per-sample metrics on log2(x+1) RSEM matrix (samples x genes).

    Metrics:
      - missingness_rate: fraction of NA genes
      - total_expression: sum across genes (log-space sum; used as a proxy sanity check)
      - median: median expression across genes
      - iqr: IQR across genes
      - pct_genes_above_threshold: percent genes > cfg.low_expr_threshold
    """
    gene_cols = _gene_columns(expr_t)
    X = expr_t[gene_cols]

    missingness = X.isna().mean(axis=1)
    total_expr = X.sum(axis=1, skipna=True)
    med = X.median(axis=1, skipna=True)
    q75 = X.quantile(0.75, axis=1, interpolation="linear")
    q25 = X.quantile(0.25, axis=1, interpolation="linear")
    iqr = q75 - q25
    pct_above = (X > cfg.low_expr_threshold).mean(axis=1)

    out = pd.DataFrame({
        "sample": expr_t["sample"].values,
        "missingness_rate": missingness.values.astype(float),
        "total_expression": total_expr.values.astype(float),
        "median": med.values.astype(float),
        "iqr": iqr.values.astype(float),
        "pct_genes_above_threshold": pct_above.values.astype(float),
    })
    return out


def flag_sample_outliers(sample_metrics: pd.DataFrame, cfg: ExpressionQCConfig) -> Tuple[pd.DataFrame, Dict]:
    """
    Flags outliers using either:
      - percentile rule (outside 1st–99th percentile), OR
      - robust z-score (MAD-based) > cfg.robust_z_thresh
    Records reasons per sample.
    """
    metrics = ["missingness_rate", "total_expression", "median", "iqr", "pct_genes_above_threshold"]
    df = sample_metrics.copy()

    reasons = {s: [] for s in df["sample"].tolist()}
    thresholds = {}

    if cfg.outlier_method == "percentile":
        lo_q = cfg.percentile_lo
        hi_q = cfg.percentile_hi
        for m in metrics:
            lo = float(df[m].quantile(lo_q))
            hi = float(df[m].quantile(hi_q))
            thresholds[m] = {"lo": lo, "hi": hi, "method": "percentile", "q_lo": lo_q, "q_hi": hi_q}
            mask_lo = df[m] < lo
            mask_hi = df[m] > hi
            for s in df.loc[mask_lo, "sample"]:
                reasons[s].append(f"{m}<p{int(lo_q*100)}")
            for s in df.loc[mask_hi, "sample"]:
                reasons[s].append(f"{m}>p{int(hi_q*100)}")

    elif cfg.outlier_method == "robust_z":
        for m in metrics:
            z = _robust_z(df[m].to_numpy(dtype=float))
            df[f"{m}_robust_z"] = z
            thr = cfg.robust_z_thresh
            thresholds[m] = {"abs_z_gt": thr, "method": "robust_z"}
            mask = np.abs(z) > thr
            for s in df.loc[mask, "sample"]:
                reasons[s].append(f"|{m}_rz|>{thr}")
    else:
        raise ValueError("cfg.outlier_method must be 'percentile' or 'robust_z'")

    df["is_outlier"] = [len(reasons[s]) > 0 for s in df["sample"]]
    df["outlier_reasons"] = [",".join(reasons[s]) for s in df["sample"]]

    report = {
        "method": cfg.outlier_method,
        "thresholds": thresholds,
        "n_outliers": int(df["is_outlier"].sum()),
        "outlier_frac": float(df["is_outlier"].mean()),
    }
    return df, report


def plot_sample_qc(sample_metrics: pd.DataFrame, out_dir: Path) -> None:
    """
    Generates histograms and boxplots for sample-level metrics.
    Deliverables:
      - results/qc/sample_qc_hist_*.png
      - results/qc/sample_qc_boxplots.png
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = ["missingness_rate", "total_expression", "median", "iqr", "pct_genes_above_threshold"]

    # Histograms
    for m in metrics:
        plt.figure()
        sample_metrics[m].plot(kind="hist", bins=50)
        plt.title(f"Sample QC histogram: {m}")
        plt.xlabel(m)
        plt.ylabel("count")
        plt.tight_layout()
        plt.savefig(out_dir / f"sample_qc_hist_{m}.png", dpi=160)
        plt.close()

    # Boxplots (single figure)
    plt.figure(figsize=(10, 4))
    sample_metrics[metrics].plot(kind="box", rot=35)
    plt.title("Sample QC boxplots")
    plt.tight_layout()
    plt.savefig(out_dir / "sample_qc_boxplots.png", dpi=160)
    plt.close()


def remove_outlier_samples(expr_t: pd.DataFrame, flagged: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Removes flagged outliers, returns (filtered_expr, removed_samples_table).
    Deliverable:
      - results/qc/removed_samples.csv (caller should save)
    """
    outliers = flagged.loc[flagged["is_outlier"], ["sample", "outlier_reasons"]].copy()
    kept = expr_t.merge(outliers[["sample"]], on="sample", how="left", indicator=True)
    filtered = kept.loc[kept["_merge"] == "left_only", expr_t.columns].copy()
    removed = outliers.sort_values("sample").reset_index(drop=True)
    return filtered, removed


# --------------------------
# Gene-level QC/filtering
# --------------------------
def gene_filtering(expr_t: pd.DataFrame, cfg: ExpressionQCConfig) -> Tuple[pd.DataFrame, Dict, pd.DataFrame]:
    """
    Applies gene-level filtering:
      - remove genes with missingness > cfg.max_gene_missing_frac
      - remove genes with variance < cfg.min_gene_var
      - keep top N genes by variance (cfg.keep_top_n_by_var)

    Returns:
      - expr_full_filtered: filtered genes (missingness/variance) but NOT topN truncated
      - report
      - expr_topN: same but restricted to top N by variance
    """
    gene_cols = _gene_columns(expr_t)
    X = expr_t[gene_cols]

    gene_missing = X.isna().mean(axis=0)
    gene_var = X.var(axis=0, skipna=True)

    keep = (gene_missing <= cfg.max_gene_missing_frac) & (gene_var >= cfg.min_gene_var)
    kept_genes = gene_missing.index[keep].tolist()

    expr_full = expr_t[list(ID_COLS) + kept_genes].copy()

    # top N by variance (computed on expr_full)
    X_full = expr_full[kept_genes]
    vars_sorted = X_full.var(axis=0, skipna=True).sort_values(ascending=False)
    top_n = min(cfg.keep_top_n_by_var, len(vars_sorted))
    top_genes = vars_sorted.head(top_n).index.tolist()

    expr_topN = expr_t[list(ID_COLS) + top_genes].copy()

    report = {
        "genes_before": int(len(gene_cols)),
        "genes_after_missing_var": int(len(kept_genes)),
        "genes_topN": int(len(top_genes)),
        "dropped_genes_missing": int((gene_missing > cfg.max_gene_missing_frac).sum()),
        "dropped_genes_lowvar": int((gene_var < cfg.min_gene_var).sum()),
        "max_gene_missing_frac": float(cfg.max_gene_missing_frac),
        "min_gene_var": float(cfg.min_gene_var),
        "keep_top_n_by_var": int(cfg.keep_top_n_by_var),
    }

    var_table = pd.DataFrame({
        "gene": vars_sorted.index,
        "variance": vars_sorted.values,
        "missing_frac": gene_missing.loc[vars_sorted.index].values,
        "is_topN": [g in set(top_genes) for g in vars_sorted.index],
    })

    return expr_full, report, expr_topN, var_table


# --------------------------
# PCA sanity
# --------------------------
def pca_sanity(expr_t: pd.DataFrame, cfg: ExpressionQCConfig, random_state: int = 0) -> Tuple[pd.DataFrame, Dict]:
    """
    Runs PCA on top-variance genes (for diagnostics).
    Returns:
      - pcs: sample + PC scores + flag (diagnostic outlier)
      - report: explained variance, counts
    """
    gene_cols = _gene_columns(expr_t)
    X = expr_t[gene_cols]

    # choose top variance genes for PCA
    vars_ = X.var(axis=0, skipna=True).sort_values(ascending=False)
    top_genes = vars_.head(min(cfg.pca_genes_for_fit, len(vars_))).index.tolist()

    Xp = X[top_genes].copy()

    # impute NaNs with gene medians ONLY for PCA stability
    med = Xp.median(axis=0, skipna=True)
    Xp = Xp.fillna(med)

    pca = PCA(
        n_components=min(cfg.pca_n_components, Xp.shape[0], Xp.shape[1]),
        random_state=random_state,
    )
    scores = pca.fit_transform(Xp.to_numpy())

    # diagnostic outlier flag based on PC z-scores
    z = (scores - scores.mean(axis=0)) / (scores.std(axis=0) + 1e-12)
    outlier = (np.abs(z) > cfg.pca_outlier_z).any(axis=1)

    pcs = pd.DataFrame(scores, columns=[f"PC{i+1}" for i in range(scores.shape[1])])
    pcs.insert(0, "sample", expr_t["sample"].values)
    pcs["pca_outlier_flag"] = outlier

    report = {
        "pca_n_components": int(scores.shape[1]),
        "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        "n_pca_outliers_flagged": int(outlier.sum()),
        "pca_outlier_frac": float(outlier.mean()),
        "genes_used_for_pca": int(len(top_genes)),
    }
    return pcs, report

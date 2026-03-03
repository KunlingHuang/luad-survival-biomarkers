from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .tcga_ids import tcga_patient_id, tcga_sample_type_code


@dataclass(frozen=True)
class ExpressionQCConfig:
    dedup_method: str = "n_non_missing"
    rz_thresh: float = 4.0
    pct_lo: float = 0.01
    pct_hi: float = 0.99
    max_missing: float = 0.10
    min_var: float = 1e-6
    top_n_var: int | None = None
    pca_n_components: int = 5
    random_seed: int = 42


def xena_expr_to_samples_by_genes(
    expr_df: pd.DataFrame,
    gene_col: str | None = None,
) -> pd.DataFrame:
    """
    Convert Xena expression matrix from genes x samples to samples x genes.
    """
    if gene_col is None:
        gene_col = expr_df.columns[0]
    if gene_col not in expr_df.columns:
        raise ValueError(f"gene_col '{gene_col}' is not in expression columns")

    expr2 = expr_df.copy().set_index(gene_col)
    expr_sg = expr2.T
    expr_sg.index.name = "sample_id"
    expr_sg = expr_sg.apply(pd.to_numeric, errors="coerce")
    return expr_sg


def build_expression_meta(expr_sg: pd.DataFrame) -> pd.DataFrame:
    """
    Build sample metadata with sample_id, patient_id, sample_type.
    """
    meta = pd.DataFrame({"sample_id": expr_sg.index})
    meta["patient_id"] = meta["sample_id"].map(tcga_patient_id)
    meta["sample_type"] = meta["sample_id"].map(tcga_sample_type_code)
    return meta


def choose_one_sample_per_patient(
    expr_sg: pd.DataFrame,
    meta: pd.DataFrame,
    method: str = "n_non_missing",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Select one representative sample per patient.
    """
    if method not in {"n_non_missing", "total_expression"}:
        raise ValueError("method must be 'n_non_missing' or 'total_expression'")

    df = expr_sg.copy()
    m = meta.set_index("sample_id", drop=False).reindex(df.index)
    if not m.index.equals(df.index):
        raise ValueError("Meta is not aligned to expression sample index.")
    if m["patient_id"].isna().any():
        n = int(m["patient_id"].isna().sum())
        raise ValueError(f"{n} samples missing patient_id; fix barcode parsing first.")

    num = df.select_dtypes(include=[np.number])
    if num.shape[1] != df.shape[1]:
        bad = df.columns[~df.columns.isin(num.columns)]
        print(f"[WARN] Dropping {len(bad)} non-numeric columns for scoring. Example: {list(bad[:5])}")

    if method == "n_non_missing":
        m["score_primary"] = num.notna().sum(axis=1)
    else:
        m["score_primary"] = num.sum(axis=1, skipna=True)

    m["score_total_expr"] = num.sum(axis=1, skipna=True)
    m["score_sample_id"] = m["sample_id"]

    m_sorted = m.sort_values(
        ["patient_id", "score_primary", "score_total_expr", "score_sample_id"],
        ascending=[True, False, False, True],
        kind="mergesort",
    )
    picked = m_sorted.groupby("patient_id", sort=False).head(1)["sample_id"].tolist()
    return df.loc[picked].copy(), m.loc[picked].copy()


def select_primary_tumor_expression(
    expr_sg: pd.DataFrame,
    meta: pd.DataFrame,
    method: str = "n_non_missing",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Keep primary tumors and then deduplicate to one sample per patient.
    """
    tumor_ids = meta.loc[meta["sample_type"] == "01", "sample_id"]
    expr_tumor = expr_sg.loc[expr_sg.index.intersection(tumor_ids)].copy()
    meta_tumor = meta.loc[meta["sample_id"].isin(expr_tumor.index)].copy()
    return choose_one_sample_per_patient(expr_tumor, meta_tumor, method=method)


def robust_z(x: np.ndarray) -> np.ndarray:
    """
    Compute robust z-score using median and MAD.
    """
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if mad == 0 or np.isnan(mad):
        return (x - med) * 0.0
    return 0.6745 * (x - med) / mad


def compute_sample_qc(expr_sg: pd.DataFrame) -> pd.DataFrame:
    """
    Compute sample-level QC metrics.
    """
    qc = pd.DataFrame(index=expr_sg.index)
    qc.index.name = "sample_id"
    qc["missing_rate"] = expr_sg.isna().mean(axis=1)
    qc["total_expression"] = expr_sg.sum(axis=1, skipna=True)
    qc["median"] = expr_sg.median(axis=1, skipna=True)
    qc["iqr"] = expr_sg.quantile(0.75, axis=1) - expr_sg.quantile(0.25, axis=1)
    qc["pct_above_1"] = (expr_sg > 1.0).mean(axis=1)

    for col in ["missing_rate", "total_expression", "median", "iqr", "pct_above_1"]:
        qc[f"rz_{col}"] = robust_z(qc[col].values)
    return qc


def flag_outliers(
    qc: pd.DataFrame,
    rz_thresh: float = 4.0,
    pct_lo: float = 0.01,
    pct_hi: float = 0.99,
) -> pd.DataFrame:
    """
    Flag sample outliers by robust-z and percentile rules.
    """
    flags = pd.DataFrame(index=qc.index)
    for col in ["missing_rate", "total_expression", "median", "iqr", "pct_above_1"]:
        lo, hi = qc[col].quantile([pct_lo, pct_hi])
        flags[f"{col}_pct"] = (qc[col] < lo) | (qc[col] > hi)
        flags[f"{col}_rz"] = np.abs(qc[f"rz_{col}"]) > rz_thresh
    flags["is_outlier"] = flags.any(axis=1)
    return flags


def filter_outlier_samples(
    expr_sg: pd.DataFrame,
    qc_flags: pd.DataFrame,
) -> pd.DataFrame:
    """
    Remove samples flagged as outliers.
    """
    keep_ids = qc_flags.index[~qc_flags["is_outlier"]]
    return expr_sg.loc[keep_ids].copy()


def gene_qc_filter(
    expr_sg: pd.DataFrame,
    max_missing: float = 0.10,
    min_var: float = 1e-6,
    top_n_var: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Filter genes by missingness and variance (optional top-N cap).
    """
    gene_missing = expr_sg.isna().mean(axis=0)
    gene_var = expr_sg.var(axis=0, skipna=True)

    keep = (gene_missing <= max_missing) & (gene_var >= min_var)
    kept_genes = gene_missing.index[keep]

    if top_n_var is None:
        top = kept_genes
    else:
        top = gene_var.loc[kept_genes].sort_values(ascending=False).head(top_n_var).index

    info = pd.DataFrame(
        {
            "missing_rate": gene_missing,
            "variance": gene_var,
            "keep_missing_var": keep,
            "keep_topN": gene_missing.index.isin(top),
        }
    )
    return expr_sg.loc[:, top].copy(), info


def run_expression_pca(
    expr_qc: pd.DataFrame,
    n_components: int = 5,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Run PCA diagnostics on QC'ed expression matrix.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    if expr_qc.empty or expr_qc.shape[1] == 0:
        return pd.DataFrame(index=expr_qc.index)

    X = expr_qc.fillna(expr_qc.median()).values
    X = StandardScaler(with_mean=True, with_std=True).fit_transform(X)

    n_comp = min(n_components, X.shape[0], X.shape[1])
    if n_comp < 1:
        return pd.DataFrame(index=expr_qc.index)

    pca = PCA(n_components=n_comp, random_state=random_seed)
    Z = pca.fit_transform(X)
    pca_df = pd.DataFrame(
        Z,
        index=expr_qc.index,
        columns=[f"PC{i+1}" for i in range(Z.shape[1])],
    )
    return pca_df


def run_expression_qc(
    expr_raw: pd.DataFrame,
    cfg: ExpressionQCConfig | None = None,
    qc_dir: Path | None = None,
    fig_dir: Path | None = None,
) -> dict[str, pd.DataFrame | dict]:
    """
    Orchestrate full expression QC pipeline.

    Expected outputs:
      - expr_sg, meta, expr_1, expr_2, expr_qc
      - sample_qc, sample_flags
      - gene_info, pca_df
      - summary
    """
    cfg = cfg or ExpressionQCConfig()

    expr_sg = xena_expr_to_samples_by_genes(expr_raw)
    meta = build_expression_meta(expr_sg)

    expr_1, meta_1 = select_primary_tumor_expression(
        expr_sg, meta, method=cfg.dedup_method
    )

    qc = compute_sample_qc(expr_1)
    flags = flag_outliers(
        qc, rz_thresh=cfg.rz_thresh, pct_lo=cfg.pct_lo, pct_hi=cfg.pct_hi
    )
    qc_out = qc.join(flags)
    expr_2 = filter_outlier_samples(expr_1, flags)

    top_n = cfg.top_n_var if cfg.top_n_var is not None else expr_2.shape[1]
    expr_qc, gene_info = gene_qc_filter(
        expr_2,
        max_missing=cfg.max_missing,
        min_var=cfg.min_var,
        top_n_var=top_n,
    )
    pca_df = run_expression_pca(expr_qc, n_components=cfg.pca_n_components, random_seed=cfg.random_seed)

    if qc_dir is not None:
        qc_dir.mkdir(parents=True, exist_ok=True)
        qc_out.to_csv(qc_dir / "expression_sample_qc.csv")
        gene_info.to_csv(qc_dir / "expression_gene_filtering.csv")

    if fig_dir is not None:
        import matplotlib.pyplot as plt

        fig_dir.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        axes = axes.ravel()
        for ax, col in zip(axes, ["missing_rate", "total_expression", "median", "iqr"]):
            ax.hist(qc[col].dropna(), bins=50)
            ax.set_title(col)
        plt.tight_layout()
        plt.savefig(fig_dir / "expression_qc_hist.png", dpi=150)
        plt.close(fig)

        if {"PC1", "PC2"}.issubset(pca_df.columns):
            fig2 = plt.figure(figsize=(6, 5))
            plt.scatter(pca_df["PC1"], pca_df["PC2"], s=8, alpha=0.7)
            plt.xlabel("PC1")
            plt.ylabel("PC2")
            plt.title("Expression PCA (QC'ed)")
            plt.tight_layout()
            plt.savefig(fig_dir / "expression_pca_pc1_pc2.png", dpi=150)
            plt.close(fig2)

    summary = {
        "expr_raw_rows": int(expr_raw.shape[0]),
        "expr_raw_cols": int(expr_raw.shape[1]),
        "expr_sg_rows": int(expr_sg.shape[0]),
        "expr_sg_cols": int(expr_sg.shape[1]),
        "patients_primary_tumor": int(meta.loc[meta["sample_type"] == "01", "patient_id"].nunique()),
        "rows_after_dedup": int(expr_1.shape[0]),
        "rows_after_outlier_qc": int(expr_2.shape[0]),
        "genes_after_qc": int(expr_qc.shape[1]),
        "n_outliers": int(flags["is_outlier"].sum()),
    }

    return {
        "expr_sg": expr_sg,
        "meta": meta,
        "meta_1": meta_1,
        "expr_1": expr_1,
        "sample_qc": qc,
        "sample_flags": flags,
        "sample_qc_with_flags": qc_out,
        "expr_2": expr_2,
        "expr_qc": expr_qc,
        "gene_info": gene_info,
        "pca_df": pca_df,
        "summary": summary,
    }

import numpy as np
import pandas as pd
import pytest

from src.qc_expression import (
    ExpressionQCConfig,
    build_expression_meta,
    choose_one_sample_per_patient,
    compute_sample_qc,
    filter_outlier_samples,
    flag_outliers,
    gene_qc_filter,
    robust_z,
    run_expression_pca,
    run_expression_qc,
    select_primary_tumor_expression,
    xena_expr_to_samples_by_genes,
)


def make_xena_expr_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "gene": ["G1", "G2", "G3"],
            "TCGA-AA-0001-01A": [1.0, 2.0, 3.0],
            "TCGA-AA-0002-01A": [1.2, 2.1, 3.2],
            "TCGA-AA-0002-11A": [0.8, 1.9, 2.8],
        }
    )


def test_xena_expr_to_samples_by_genes() -> None:
    expr_sg = xena_expr_to_samples_by_genes(make_xena_expr_df())
    assert expr_sg.index.name == "sample_id"
    assert list(expr_sg.columns) == ["G1", "G2", "G3"]
    assert "TCGA-AA-0001-01A" in expr_sg.index


def test_build_expression_meta() -> None:
    expr_sg = xena_expr_to_samples_by_genes(make_xena_expr_df())
    meta = build_expression_meta(expr_sg)
    assert {"sample_id", "patient_id", "sample_type"}.issubset(meta.columns)
    row = meta.loc[meta["sample_id"] == "TCGA-AA-0002-11A"].iloc[0]
    assert row["patient_id"] == "TCGA-AA-0002"
    assert row["sample_type"] == "11"


def test_choose_one_sample_per_patient() -> None:
    expr_sg = xena_expr_to_samples_by_genes(make_xena_expr_df())
    expr_sg.loc["TCGA-AA-0002-01A", "G1"] = np.nan
    meta = build_expression_meta(expr_sg)
    expr_1, meta_1 = choose_one_sample_per_patient(expr_sg, meta, method="n_non_missing")
    assert expr_1.shape[0] == 2
    assert meta_1["patient_id"].nunique() == 2
    assert "TCGA-AA-0002-11A" in expr_1.index


def test_choose_one_sample_per_patient_invalid_method_raises() -> None:
    expr_sg = xena_expr_to_samples_by_genes(make_xena_expr_df())
    meta = build_expression_meta(expr_sg)
    with pytest.raises(ValueError):
        choose_one_sample_per_patient(expr_sg, meta, method="bad")


def test_select_primary_tumor_expression() -> None:
    expr_sg = xena_expr_to_samples_by_genes(make_xena_expr_df())
    meta = build_expression_meta(expr_sg)
    expr_1, meta_1 = select_primary_tumor_expression(expr_sg, meta)
    assert expr_1.shape[0] == 2
    assert set(meta_1["sample_type"]) == {"01"}


def test_robust_z_constant_returns_zeros() -> None:
    z = robust_z(np.array([3.0, 3.0, 3.0]))
    assert np.allclose(z, 0.0)


def test_compute_sample_qc() -> None:
    expr_sg = xena_expr_to_samples_by_genes(make_xena_expr_df())
    qc = compute_sample_qc(expr_sg)
    expected = {
        "missing_rate",
        "total_expression",
        "median",
        "iqr",
        "pct_above_1",
        "rz_missing_rate",
        "rz_total_expression",
        "rz_median",
        "rz_iqr",
        "rz_pct_above_1",
    }
    assert expected.issubset(qc.columns)
    assert qc.index.name == "sample_id"


def test_flag_outliers_and_filter() -> None:
    qc = pd.DataFrame(
        {
            "missing_rate": [0.01, 0.02, 0.9],
            "total_expression": [100.0, 101.0, 5.0],
            "median": [2.0, 2.1, 0.1],
            "iqr": [1.0, 1.0, 0.01],
            "pct_above_1": [0.8, 0.82, 0.02],
            "rz_missing_rate": [0.0, 0.1, 10.0],
            "rz_total_expression": [0.0, 0.1, -10.0],
            "rz_median": [0.0, 0.1, -10.0],
            "rz_iqr": [0.0, 0.1, -10.0],
            "rz_pct_above_1": [0.0, 0.1, -10.0],
        },
        index=["S1", "S2", "S3"],
    )
    flags = flag_outliers(qc, rz_thresh=4.0, pct_lo=0.0, pct_hi=1.0)
    assert flags.loc["S3", "is_outlier"]

    expr = pd.DataFrame({"G1": [1, 2, 3]}, index=["S1", "S2", "S3"])
    filtered = filter_outlier_samples(expr, flags)
    assert list(filtered.index) == ["S1", "S2"]


def test_gene_qc_filter() -> None:
    expr = pd.DataFrame(
        {
            "G1": [1.0, 1.1, 1.2],
            "G2": [2.0, 2.0, 2.0],  # low variance
            "G3": [np.nan, np.nan, 3.0],  # high missingness
        },
        index=["S1", "S2", "S3"],
    )
    filtered, info = gene_qc_filter(expr, max_missing=0.5, min_var=1e-6, top_n_var=None)
    assert list(filtered.columns) == ["G1"]
    assert {"missing_rate", "variance", "keep_missing_var", "keep_topN"}.issubset(info.columns)


def test_run_expression_pca() -> None:
    expr = pd.DataFrame(
        {
            "G1": [1.0, 1.2, 0.8],
            "G2": [2.0, 2.1, 1.9],
            "G3": [3.0, 3.2, 2.8],
        },
        index=["S1", "S2", "S3"],
    )
    pca_df = run_expression_pca(expr, n_components=2, random_seed=42)
    assert list(pca_df.columns) == ["PC1", "PC2"]
    assert list(pca_df.index) == ["S1", "S2", "S3"]


def test_run_expression_qc_integration() -> None:
    cfg = ExpressionQCConfig(
        dedup_method="n_non_missing",
        rz_thresh=100.0,
        pct_lo=0.0,
        pct_hi=1.0,
        max_missing=1.0,
        min_var=-1.0,
        top_n_var=None,
        pca_n_components=2,
        random_seed=42,
    )
    out = run_expression_qc(make_xena_expr_df(), cfg=cfg)
    expected_keys = {
        "expr_sg",
        "meta",
        "meta_1",
        "expr_1",
        "sample_qc",
        "sample_flags",
        "sample_qc_with_flags",
        "expr_2",
        "expr_qc",
        "gene_info",
        "pca_df",
        "summary",
    }
    assert expected_keys.issubset(out.keys())
    assert isinstance(out["summary"], dict)

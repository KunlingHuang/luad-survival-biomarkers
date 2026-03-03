from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

import pandas as pd
import pytest

import scripts.run_qc_pipeline as rp


def test_parse_args_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["run_qc_pipeline.py"])
    args = rp.parse_args()
    assert args.out_processed == "data/processed"
    assert args.out_qc == "results/qc"
    assert args.out_fig == "fig/qc"
    assert args.dedup_method == "n_non_missing"
    assert args.top_n_var == -1


def test_build_expression_config_top_n_none() -> None:
    args = SimpleNamespace(
        dedup_method="n_non_missing",
        rz_thresh=4.0,
        pct_lo=0.01,
        pct_hi=0.99,
        max_missing=0.10,
        min_var=1e-6,
        top_n_var=-1,
        pca_n_components=5,
        random_seed=42,
    )
    cfg = rp.build_expression_config(args)
    assert cfg.top_n_var is None
    assert cfg.dedup_method == "n_non_missing"


def test_build_pipeline_summary() -> None:
    surv_res = {"summary": {"a": 1}}
    clin_res = {"summary": {"b": 2}}
    expr_res = {"summary": {"c": 3}}
    merge_res = {"summary": {"d": 4}}
    out = rp.build_pipeline_summary(surv_res, clin_res, expr_res, merge_res)
    assert out == {
        "survival": {"a": 1},
        "clinical": {"b": 2},
        "expression": {"c": 3},
        "merge": {"d": 4},
    }


def test_run_pipeline_fails_on_survival_contradictions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(rp, "resolve_project_paths", lambda: SimpleNamespace(root=tmp_path))
    monkeypatch.setattr(rp, "load_raw_tables", lambda paths: (pd.DataFrame(), pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(
        rp,
        "run_survival_qc",
        lambda surv: {
            "summary": {"patients_with_contradictions": 1},
            "qc_surv_sample_no_dup": pd.DataFrame(),
            "missingness_raw": pd.Series(dtype=float),
            "missingness_qc": pd.Series(dtype=float),
            "contradiction_flags": pd.DataFrame(),
        },
    )

    with pytest.raises(RuntimeError):
        rp.run_pipeline(
            processed_dir=tmp_path / "processed",
            qc_dir=tmp_path / "qc",
            fig_dir=tmp_path / "fig",
            fail_on_surv_contradictions=True,
        )


def test_run_pipeline_happy_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(rp, "resolve_project_paths", lambda: SimpleNamespace(root=tmp_path))
    monkeypatch.setattr(rp, "load_raw_tables", lambda paths: (pd.DataFrame(), pd.DataFrame(), pd.DataFrame()))

    surv_res = {
        "summary": {"patients_with_contradictions": 0, "patients_raw": 3, "patients_qc": 2},
        "qc_surv_sample_no_dup": pd.DataFrame({"patient_id": ["P1", "P2"]}),
        "missingness_raw": pd.Series(dtype=float),
        "missingness_qc": pd.Series(dtype=float),
        "contradiction_flags": pd.DataFrame(),
    }
    clin_res = {
        "summary": {"patients_raw": 4, "patients_qc": 2, "patients_with_contradictions": 0},
        "qc_sample_clin": pd.DataFrame({"patient_id": ["P1", "P2"]}),
        "missingness": pd.Series(dtype=float),
        "contradiction_flags": pd.DataFrame(),
    }
    expr_res = {
        "summary": {"patients_primary_tumor": 2, "rows_after_dedup": 2, "rows_after_outlier_qc": 2},
        "expr_qc": pd.DataFrame({"G1": [1.0, 2.0]}, index=["TCGA-AA-0001-01A", "TCGA-AA-0002-01A"]),
        "meta_1": pd.DataFrame(),
        "pca_df": pd.DataFrame(),
    }
    merge_res = {
        "summary": {"patients_common": 2, "rows_final_merged": 2, "cols_final_merged": 5},
        "common_ids": pd.Index(["P1", "P2"], name="patient_id"),
        "merged": pd.DataFrame({"patient_id": ["P1", "P2"], "G1": [1.0, 2.0]}),
    }

    monkeypatch.setattr(rp, "run_survival_qc", lambda surv: surv_res)
    monkeypatch.setattr(rp, "run_clinical_qc", lambda clin: clin_res)
    monkeypatch.setattr(rp, "run_expression_qc", lambda expr_raw, cfg, qc_dir, fig_dir: expr_res)
    monkeypatch.setattr(
        rp,
        "run_merge_cohorts",
        lambda qc_surv, qc_clin, expr_qc: merge_res,
    )

    # Avoid heavy write paths in unit tests.
    monkeypatch.setattr(rp, "write_survival_outputs", lambda *args, **kwargs: None)
    monkeypatch.setattr(rp, "write_clinical_outputs", lambda *args, **kwargs: None)
    monkeypatch.setattr(rp, "write_expression_outputs", lambda *args, **kwargs: None)
    monkeypatch.setattr(rp, "write_merge_outputs", lambda *args, **kwargs: None)
    monkeypatch.setattr(rp, "write_pipeline_summary", lambda *args, **kwargs: None)

    out = rp.run_pipeline(
        processed_dir=tmp_path / "processed",
        qc_dir=tmp_path / "qc",
        fig_dir=tmp_path / "fig",
        fail_on_surv_contradictions=True,
    )
    assert set(out.keys()) == {"surv_res", "clin_res", "expr_res", "merge_res", "summary"}
    assert out["summary"]["merge"]["patients_common"] == 2


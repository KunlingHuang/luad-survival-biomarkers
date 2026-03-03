import pandas as pd
import pytest

from src.merge_cohorts import (
    build_expression_patient_table,
    filter_to_common_patients,
    intersect_patient_ids,
    merge_survival_clinical,
    merge_with_expression,
    run_merge_cohorts,
)


def make_inputs():
    qc_surv = pd.DataFrame(
        {
            "sample_id": ["TCGA-AA-0001-01A", "TCGA-AA-0002-01A", "TCGA-AA-0003-01A"],
            "patient_id": ["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003"],
            "OS": [1, 0, 1],
            "OS.time": [100, 200, 300],
            "PFI": [1, 0, 1],
            "PFI.time": [80, 150, 250],
        }
    )
    qc_clin = pd.DataFrame(
        {
            "sample_id": ["TCGA-AA-0001-01A", "TCGA-AA-0002-01A", "TCGA-AA-0004-01A"],
            "patient_id": ["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0004"],
            "age": [60, 55, 70],
            "stage": ["II", "I", "III"],
        }
    )
    expr_qc = pd.DataFrame(
        {
            "G1": [1.0, 2.0, 4.0],
            "G2": [3.0, 4.0, 5.0],
        },
        index=["TCGA-AA-0001-01A", "TCGA-AA-0002-01A", "TCGA-AA-0005-01A"],
    )
    return qc_surv, qc_clin, expr_qc


def test_build_expression_patient_table() -> None:
    _, _, expr_qc = make_inputs()
    expr_patient = build_expression_patient_table(expr_qc)
    assert "patient_id" in expr_patient.columns
    assert expr_patient["patient_id"].tolist() == [
        "TCGA-AA-0001",
        "TCGA-AA-0002",
        "TCGA-AA-0005",
    ]


def test_build_expression_patient_table_raises_on_duplicate_patient() -> None:
    expr_qc = pd.DataFrame(
        {"G1": [1.0, 2.0]},
        index=["TCGA-AA-0001-01A", "TCGA-AA-0001-11A"],
    )
    with pytest.raises(ValueError):
        build_expression_patient_table(expr_qc)


def test_intersect_patient_ids() -> None:
    qc_surv, qc_clin, expr_qc = make_inputs()
    expr_patient = build_expression_patient_table(expr_qc)
    common_ids, summary = intersect_patient_ids(qc_surv, qc_clin, expr_patient)
    assert set(common_ids) == {"TCGA-AA-0001", "TCGA-AA-0002"}
    assert summary["patients_common"] == 2


def test_filter_to_common_patients() -> None:
    qc_surv, qc_clin, expr_qc = make_inputs()
    expr_patient = build_expression_patient_table(expr_qc)
    common_ids, _ = intersect_patient_ids(qc_surv, qc_clin, expr_patient)
    surv_common, clin_common, expr_common = filter_to_common_patients(
        qc_surv, qc_clin, expr_patient, common_ids
    )
    assert set(surv_common["patient_id"]) == {"TCGA-AA-0001", "TCGA-AA-0002"}
    assert set(clin_common["patient_id"]) == {"TCGA-AA-0001", "TCGA-AA-0002"}
    assert set(expr_common["patient_id"]) == {"TCGA-AA-0001", "TCGA-AA-0002"}


def test_merge_survival_clinical_and_expression() -> None:
    qc_surv, qc_clin, expr_qc = make_inputs()
    expr_patient = build_expression_patient_table(expr_qc)
    common_ids, _ = intersect_patient_ids(qc_surv, qc_clin, expr_patient)
    surv_common, clin_common, expr_common = filter_to_common_patients(
        qc_surv, qc_clin, expr_patient, common_ids
    )
    base = merge_survival_clinical(surv_common, clin_common)
    merged = merge_with_expression(base, expr_common)
    assert merged.shape[0] == 2
    assert "G1" in merged.columns
    assert "age" in merged.columns


def test_run_merge_cohorts() -> None:
    qc_surv, qc_clin, expr_qc = make_inputs()
    out = run_merge_cohorts(qc_surv, qc_clin, expr_qc)
    assert out["merged"].shape[0] == 2
    assert out["summary"]["patients_common"] == 2
    assert out["summary"]["rows_final_merged"] == 2


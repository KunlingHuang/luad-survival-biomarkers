from __future__ import annotations

import pandas as pd

from .tcga_ids import tcga_patient_id


def build_expression_patient_table(expr_qc: pd.DataFrame) -> pd.DataFrame:
    """
    Build a patient-keyed expression table from sample-indexed expression matrix.
    Expects expr_qc index to be sample_id.
    """
    expr_patient = expr_qc.copy()
    expr_patient["patient_id"] = expr_patient.index.map(tcga_patient_id)

    if expr_patient["patient_id"].isna().any():
        n = int(expr_patient["patient_id"].isna().sum())
        raise ValueError(f"{n} expression rows have unparsable patient_id from sample index.")

    if expr_patient["patient_id"].duplicated().any():
        n = int(expr_patient["patient_id"].duplicated().sum())
        raise ValueError(
            f"Expression table has {n} duplicated patient_id rows; expected one sample per patient."
        )
    return expr_patient


def intersect_patient_ids(
    qc_surv: pd.DataFrame,
    qc_clin: pd.DataFrame,
    expr_patient: pd.DataFrame,
) -> tuple[pd.Index, dict[str, int]]:
    if "patient_id" not in qc_surv.columns:
        raise ValueError("qc_surv is missing patient_id column.")
    if "patient_id" not in qc_clin.columns:
        raise ValueError("qc_clin is missing patient_id column.")
    if "patient_id" not in expr_patient.columns:
        raise ValueError("expr_patient is missing patient_id column.")

    ids_surv = pd.Index(qc_surv["patient_id"].dropna().unique(), name="patient_id")
    ids_clin = pd.Index(qc_clin["patient_id"].dropna().unique(), name="patient_id")
    ids_expr = pd.Index(expr_patient["patient_id"].dropna().unique(), name="patient_id")

    common_ids = ids_surv.intersection(ids_clin).intersection(ids_expr)
    summary = {
        "patients_survival": int(len(ids_surv)),
        "patients_clinical": int(len(ids_clin)),
        "patients_expression": int(len(ids_expr)),
        "patients_common": int(len(common_ids)),
    }
    return common_ids, summary


def filter_to_common_patients(
    qc_surv: pd.DataFrame,
    qc_clin: pd.DataFrame,
    expr_patient: pd.DataFrame,
    common_ids: pd.Index,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    surv_common = (
        qc_surv[qc_surv["patient_id"].isin(common_ids)]
        .sort_values("patient_id")
        .drop_duplicates("patient_id")
        .copy()
    )
    clin_common = (
        qc_clin[qc_clin["patient_id"].isin(common_ids)]
        .sort_values("patient_id")
        .drop_duplicates("patient_id")
        .copy()
    )
    expr_common = (
        expr_patient[expr_patient["patient_id"].isin(common_ids)]
        .sort_values("patient_id")
        .drop_duplicates("patient_id")
        .copy()
    )
    return surv_common, clin_common, expr_common


def merge_survival_clinical(
    qc_surv_common: pd.DataFrame,
    qc_clin_common: pd.DataFrame,
) -> pd.DataFrame:
    return qc_surv_common.merge(
        qc_clin_common,
        on=["sample_id", "patient_id"],
        how="inner",
    )


def merge_with_expression(
    base: pd.DataFrame,
    expr_patient_common: pd.DataFrame,
) -> pd.DataFrame:
    expr_idx = expr_patient_common.set_index("patient_id")
    merged = base.merge(
        expr_idx,
        left_on="patient_id",
        right_index=True,
        how="inner",
        suffixes=("_clin", ""),   # AKT1_clin from base, AKT1 from expr
    )
    return merged


def run_merge_cohorts(
    qc_surv: pd.DataFrame,
    qc_clin: pd.DataFrame,
    expr_qc: pd.DataFrame,
) -> dict[str, pd.DataFrame | pd.Index | dict]:
    expr_patient = build_expression_patient_table(expr_qc)
    common_ids, count_summary = intersect_patient_ids(qc_surv, qc_clin, expr_patient)
    surv_common, clin_common, expr_common = filter_to_common_patients(
        qc_surv, qc_clin, expr_patient, common_ids
    )

    base = merge_survival_clinical(surv_common, clin_common)
    merged = merge_with_expression(base, expr_common)

    if merged["patient_id"].duplicated().any():
        n = int(merged["patient_id"].duplicated().sum())
        raise ValueError(f"Merged table contains {n} duplicated patient_id rows.")

    summary = {
        **count_summary,
        "rows_base_merged": int(base.shape[0]),
        "cols_base_merged": int(base.shape[1]),
        "rows_final_merged": int(merged.shape[0]),
        "cols_final_merged": int(merged.shape[1]),
    }

    return {
        "expr_patient": expr_patient,
        "common_ids": common_ids,
        "surv_common": surv_common,
        "clin_common": clin_common,
        "expr_common": expr_common,
        "base": base,
        "merged": merged,
        "summary": summary,
    }


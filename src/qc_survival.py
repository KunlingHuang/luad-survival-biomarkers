from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.tcga_ids import tcga_patient_id, tcga_sample_type_code


@dataclass(frozen=True)
class SurvivalQCConfig:
    required_cols: tuple[str, ...] = ("OS", "OS.time", "PFI", "PFI.time")
    primary_tumor_code: str = "01"


def validate_survival_columns(surv: pd.DataFrame, required_cols: tuple[str, ...]) -> None:
    missing = [c for c in required_cols if c not in surv.columns]
    if missing:
        raise ValueError(f"Missing required survival columns: {missing}")


def normalize_survival_ids(surv: pd.DataFrame) -> pd.DataFrame:
    out = surv.copy()

    if "sample_id" not in out.columns:
        if "sample" in out.columns:
            out = out.rename(columns={"sample": "sample_id"})
        else:
            raise ValueError("No sample_id or sample column found in survival table.")

    if "_PATIENT" in out.columns:
        out["patient_id"] = out["_PATIENT"]
    elif "patient_id" not in out.columns:
        out["patient_id"] = out["sample_id"].map(tcga_patient_id)

    if "patient_id" not in out.columns:
        raise ValueError("Could not create patient_id column in survival table.")

    out["sample_type_code"] = out["sample_id"].map(tcga_sample_type_code)
    return out


def survival_missingness(surv: pd.DataFrame, cols: tuple[str, ...]) -> pd.Series:
    return surv[list(cols)].isna().mean().sort_values(ascending=False)


def find_survival_contradictions(surv: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    # Contradiction: same patient has >1 unique non-null value in any endpoint column.
    return (
        surv.groupby("patient_id")[list(cols)]
        .agg(lambda s: s.dropna().nunique())
        .gt(1)
    )


def build_qc_survival_cohort(
    surv: pd.DataFrame,
    cfg: SurvivalQCConfig,
) -> pd.DataFrame:
    qc = (
        surv[
            (surv["sample_type_code"] == cfg.primary_tumor_code)
            & surv["OS"].notna()
            & surv["PFI"].notna()
        ]
        .sort_values("patient_id")
        .drop_duplicates("patient_id")
    )
    keep_cols = ["sample_id", "patient_id", *cfg.required_cols]
    return qc[keep_cols].copy()


def run_survival_qc(
    surv: pd.DataFrame,
    cfg: SurvivalQCConfig | None = None,
) -> dict[str, pd.DataFrame | pd.Series | dict]:
    cfg = cfg or SurvivalQCConfig()

    surv_norm = normalize_survival_ids(surv)
    validate_survival_columns(surv_norm, cfg.required_cols)

    missing_raw = survival_missingness(surv_norm, cfg.required_cols)
    contradictions = find_survival_contradictions(surv_norm, cfg.required_cols)
    patients_contrad = contradictions.any(axis=1)
    n_contrad = int(patients_contrad.sum())

    if n_contrad == 0:
        qc_surv = build_qc_survival_cohort(surv_norm, cfg)
        missing_qc = survival_missingness(qc_surv, cfg.required_cols)
    else:
        qc_surv = surv_norm.iloc[0:0][["sample_id", "patient_id", *cfg.required_cols]].copy()
        missing_qc = qc_surv[list(cfg.required_cols)].isna().mean().sort_values(ascending=False)

    summary = {
        "rows_raw": int(surv_norm.shape[0]),
        "patients_raw": int(surv_norm["patient_id"].nunique(dropna=True)),
        "rows_qc": int(qc_surv.shape[0]),
        "patients_qc": int(qc_surv["patient_id"].nunique(dropna=True)),
        "patients_with_contradictions": n_contrad,
    }

    return {
        "surv_normalized": surv_norm,
        "qc_surv_sample_no_dup": qc_surv,
        "missingness_raw": missing_raw,
        "missingness_qc": missing_qc,
        "contradiction_flags": contradictions,
        "summary": summary,
    }


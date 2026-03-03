from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.tcga_ids import tcga_patient_id, tcga_sample_type_code


@dataclass(frozen=True)
class ClinicalQCConfig:
    primary_tumor_code: str = "01"
    sample_col_candidates: tuple[str, ...] = ("sample_id", "sampleID")
    exclude_contradiction_cols: tuple[str, ...] = ("sample_id", "patient_id")


def normalize_clinical_ids(
    clin: pd.DataFrame,
    cfg: ClinicalQCConfig | None = None,
) -> pd.DataFrame:
    """
    Standardize clinical schema to notebook conventions:
      - sampleID -> sample_id
      - patient_id parsed from sample_id
      - tumor_type parsed from sample_id
      - sample_id/patient_id placed first
    """
    cfg = cfg or ClinicalQCConfig()
    out = clin.copy()

    if "sample_id" not in out.columns:
        if "sampleID" in out.columns:
            out = out.rename(columns={"sampleID": "sample_id"})
        else:
            raise ValueError("No sample_id or sampleID column found in clinical table.")

    out["patient_id"] = out["sample_id"].map(tcga_patient_id)
    out["tumor_type"] = out["sample_id"].map(tcga_sample_type_code)

    front = ["sample_id", "patient_id"]
    cols = front + [c for c in out.columns if c not in set(front)]
    out = out[cols]
    return out


def clinical_missingness(clin: pd.DataFrame) -> pd.Series:
    """Missingness summary sorted by lowest missingness first."""
    return clin.isna().mean().sort_values(ascending=True)


def find_clinical_contradictions(
    clin: pd.DataFrame,
    exclude_cols: tuple[str, ...] = ("sample_id", "patient_id"),
) -> pd.DataFrame:
    """
    Contradiction table by patient:
    True means patient has >1 unique non-null value for that column.
    """
    check_cols = [c for c in clin.columns if c not in set(exclude_cols)]
    if not check_cols:
        return pd.DataFrame(index=clin["patient_id"].dropna().unique())

    return (
        clin.groupby("patient_id")[check_cols]
        .agg(lambda s: s.dropna().nunique() > 1)
    )


def build_qc_sample_clin(
    clin: pd.DataFrame,
    primary_tumor_code: str = "01",
) -> pd.DataFrame:
    """Primary-tumor-only clinical table."""
    primary = clin["tumor_type"] == primary_tumor_code
    cols = ["sample_id", "patient_id"] + [c for c in clin.columns if c not in {"sample_id", "patient_id"}]
    return clin.loc[primary, cols].copy()


def clinical_summary(
    clin_normalized: pd.DataFrame,
    qc_sample_clin: pd.DataFrame,
    contradiction_flags: pd.DataFrame,
) -> dict[str, int]:
    patients_contrad = contradiction_flags.any(axis=1) if not contradiction_flags.empty else pd.Series(dtype=bool)
    return {
        "rows_raw": int(clin_normalized.shape[0]),
        "patients_raw": int(clin_normalized["patient_id"].nunique(dropna=True)),
        "samples_raw": int(clin_normalized["sample_id"].nunique(dropna=True)),
        "rows_qc": int(qc_sample_clin.shape[0]),
        "patients_qc": int(qc_sample_clin["patient_id"].nunique(dropna=True)),
        "patients_with_contradictions": int(patients_contrad.sum()) if len(patients_contrad) else 0,
    }


def run_clinical_qc(
    clin: pd.DataFrame,
    cfg: ClinicalQCConfig | None = None,
) -> dict[str, pd.DataFrame | pd.Series | dict]:
    cfg = cfg or ClinicalQCConfig()

    clin_norm = normalize_clinical_ids(clin, cfg)
    missingness = clinical_missingness(clin_norm)
    contradictions = find_clinical_contradictions(
        clin_norm, exclude_cols=cfg.exclude_contradiction_cols
    )
    qc_sample_clin = build_qc_sample_clin(clin_norm, cfg.primary_tumor_code)
    summary = clinical_summary(clin_norm, qc_sample_clin, contradictions)

    return {
        "clin_normalized": clin_norm,
        "qc_sample_clin": qc_sample_clin,
        "missingness": missingness,
        "contradiction_flags": contradictions,
        "summary": summary,
    }


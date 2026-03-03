import pandas as pd
import pytest

from src.qc_survival import (
    SurvivalQCConfig,
    build_qc_survival_cohort,
    find_survival_contradictions,
    normalize_survival_ids,
    run_survival_qc,
    validate_survival_columns,
)


def make_survival_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sample": ["TCGA-AA-0001-01A", "TCGA-AA-0002-01A", "TCGA-AA-0002-11A"],
            "_PATIENT": ["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0002"],
            "OS": [1, 0, 0],
            "OS.time": [100, 200, 200],
            "PFI": [1, 0, 0],
            "PFI.time": [80, 150, 150],
        }
    )


def test_normalize_survival_ids() -> None:
    out = normalize_survival_ids(make_survival_df())
    assert "sample_id" in out.columns
    assert "patient_id" in out.columns
    assert "sample_type_code" in out.columns


def test_validate_survival_columns_raises() -> None:
    bad = make_survival_df().drop(columns=["PFI.time"])
    with pytest.raises(ValueError):
        validate_survival_columns(bad, ("OS", "OS.time", "PFI", "PFI.time"))


def test_find_survival_contradictions_detects_conflict() -> None:
    df = make_survival_df().copy()
    df.loc[2, "OS"] = 1  # same patient, conflicting OS
    out = normalize_survival_ids(df)
    flags = find_survival_contradictions(out, ("OS", "OS.time", "PFI", "PFI.time"))
    assert flags.loc["TCGA-AA-0002", "OS"]


def test_build_qc_survival_keeps_primary_and_dedups() -> None:
    out = normalize_survival_ids(make_survival_df())
    qc = build_qc_survival_cohort(out, SurvivalQCConfig())
    assert qc["patient_id"].nunique() == len(qc)
    assert set(qc.columns) == {"sample_id", "patient_id", "OS", "OS.time", "PFI", "PFI.time"}


def test_run_survival_qc_returns_empty_qc_when_contradictions_exist() -> None:
    df = make_survival_df().copy()
    df.loc[2, "OS"] = 1
    result = run_survival_qc(df)
    assert result["summary"]["patients_with_contradictions"] == 1
    assert result["qc_surv_sample_no_dup"].empty


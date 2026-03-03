import pandas as pd

from src.qc_clinical import (
    build_qc_sample_clin,
    clinical_missingness,
    find_clinical_contradictions,
    normalize_clinical_ids,
    run_clinical_qc,
)


def make_clin_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sampleID": [
                "TCGA-AA-0001-01A",
                "TCGA-AA-0002-01A",
                "TCGA-AA-0002-11A",
            ],
            "age_at_diagnosis": [60, 55, 55],
            "stage": ["II", "I", "I"],
        }
    )


def test_normalize_clinical_ids_renames_and_parses_ids() -> None:
    out = normalize_clinical_ids(make_clin_df())
    assert "sample_id" in out.columns
    assert "patient_id" in out.columns
    assert "tumor_type" in out.columns
    assert out.columns[0] == "sample_id"
    assert out.columns[1] == "patient_id"


def test_clinical_missingness_sorted_ascending() -> None:
    df = normalize_clinical_ids(make_clin_df())
    miss = clinical_missingness(df)
    vals = miss.values.tolist()
    assert vals == sorted(vals)


def test_find_clinical_contradictions_detects_conflict() -> None:
    df = normalize_clinical_ids(make_clin_df())
    df.loc[df["sample_id"] == "TCGA-AA-0002-11A", "stage"] = "III"
    flags = find_clinical_contradictions(df, exclude_cols=("sample_id", "patient_id"))
    assert flags.loc["TCGA-AA-0002", "stage"]


def test_build_qc_sample_clin_keeps_primary_only() -> None:
    df = normalize_clinical_ids(make_clin_df())
    qc = build_qc_sample_clin(df, primary_tumor_code="01")
    assert (qc["tumor_type"] == "01").all()
    assert len(qc) == 2


def test_run_clinical_qc_returns_expected_keys_and_counts() -> None:
    result = run_clinical_qc(make_clin_df())
    assert set(result.keys()) == {
        "clin_normalized",
        "qc_sample_clin",
        "missingness",
        "contradiction_flags",
        "summary",
    }
    assert result["summary"]["rows_raw"] == 3
    assert result["summary"]["rows_qc"] == 2


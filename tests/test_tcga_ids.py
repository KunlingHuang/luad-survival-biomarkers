import pandas as pd

from src.tcga_ids import tcga_patient_id, tcga_sample_type_code


def test_tcga_patient_id_valid() -> None:
    assert tcga_patient_id("TCGA-44-2655-01A-01R-1850-01") == "TCGA-44-2655"


def test_tcga_patient_id_invalid() -> None:
    assert pd.isna(tcga_patient_id("bad"))


def test_tcga_sample_type_code_valid() -> None:
    assert tcga_sample_type_code("TCGA-44-2655-01A-01R-1850-01") == "01"


def test_tcga_sample_type_code_invalid() -> None:
    assert pd.isna(tcga_sample_type_code("bad"))


from __future__ import annotations

import pandas as pd


def tcga_patient_id(sample_id: str) -> str | float:
    """
    Extract TCGA patient ID from barcode.
    Example: TCGA-XX-YYYY-01A -> TCGA-XX-YYYY
    """
    if isinstance(sample_id, str) and len(sample_id) >= 12:
        return sample_id[:12]
    return pd.NA


def tcga_sample_type_code(sample_id: str) -> str | float:
    """
    Extract TCGA sample type code from barcode.
    Example: TCGA-XX-YYYY-01A -> 01
    """
    if isinstance(sample_id, str) and len(sample_id) >= 15:
        return sample_id[13:15]
    return pd.NA


from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_raw: Path
    data_processed: Path
    results_qc: Path


def find_repo_root(start: Path | None = None) -> Path:
    """Find repository root by walking up until a .git directory is found."""
    cur = (start or Path.cwd()).resolve()
    while cur != cur.parent:
        if (cur / ".git").exists():
            return cur
        cur = cur.parent
    raise RuntimeError("Could not find project root (.git).")


def resolve_project_paths(start: Path | None = None, create_dirs: bool = True) -> ProjectPaths:
    """Resolve canonical project paths from repository root."""
    root = find_repo_root(start)
    paths = ProjectPaths(
        root=root,
        data_raw=root / "data" / "raw",
        data_processed=root / "data" / "processed",
        results_qc=root / "results" / "qc",
    )
    if create_dirs:
        paths.data_raw.mkdir(parents=True, exist_ok=True)
        paths.data_processed.mkdir(parents=True, exist_ok=True)
        paths.results_qc.mkdir(parents=True, exist_ok=True)
    return paths


def raw_file_paths(paths: ProjectPaths) -> dict[str, Path]:
    """Return raw input file paths used by the QC notebook/pipeline."""
    return {
        "surv": paths.data_raw / "LUAD_survival.txt",
        "clin": paths.data_raw / "LUAD_clinicalMatrix",
        "expr": paths.data_raw / "HiSeqV2.gz",
    }


def load_raw_tables(paths: ProjectPaths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw LUAD survival, clinical, and expression tables."""
    files = raw_file_paths(paths)
    surv = pd.read_csv(files["surv"], sep="\t", compression="infer")
    clin = pd.read_csv(files["clin"], sep="\t", compression="infer")
    expr = pd.read_csv(files["expr"], sep="\t", compression="gzip")
    return surv, clin, expr


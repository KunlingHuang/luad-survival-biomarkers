from src.io import raw_file_paths, resolve_project_paths


def test_resolve_project_paths_shapes() -> None:
    p = resolve_project_paths()
    assert p.root.exists()
    assert p.data_raw.exists()
    assert p.data_processed.exists()
    assert p.results_qc.exists()


def test_raw_file_paths_names() -> None:
    p = resolve_project_paths()
    files = raw_file_paths(p)
    assert files["surv"].name == "LUAD_survival.txt"
    assert files["clin"].name == "LUAD_clinicalMatrix"
    assert files["expr"].name == "HiSeqV2.gz"


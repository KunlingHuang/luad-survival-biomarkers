#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.io import load_raw_tables, resolve_project_paths
from src.merge_cohorts import run_merge_cohorts
from src.qc_clinical import run_clinical_qc
from src.qc_expression import ExpressionQCConfig, run_expression_qc
from src.qc_survival import run_survival_qc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full LUAD QC pipeline.")
    # Input files
    parser.add_argument(
        "--surv-path",
        default=None,
        help="Optional path to survival TSV (default: data/raw/LUAD_survival.txt).",
    )
    parser.add_argument(
        "--clin-path",
        default=None,
        help="Optional path to clinical TSV (default: data/raw/LUAD_clinicalMatrix).",
    )
    parser.add_argument(
        "--expr-path",
        default=None,
        help="Optional path to expression matrix TSV/GZ (default: data/raw/HiSeqV2.gz).",
    )
    parser.add_argument(
        "--fail-on-surv-contradictions",
        action="store_true",
        help="Fail if survival contradictions are detected.",
    )
    
    # Output files
    parser.add_argument("--out-processed", default="data/processed", help="Processed output directory.")
    parser.add_argument("--out-qc", default="results/qc", help="QC output directory.")
    parser.add_argument("--out-fig", default="fig/qc", help="Figure output directory.")

    # Expression QC knobs
    parser.add_argument(
        "--dedup-method",
        default="n_non_missing",
        choices=["n_non_missing", "total_expression"],
        help="Method to pick one expression sample per patient.",
    )
    parser.add_argument(
        "--rz-thresh",
        type=float,
        default=4.0,
        help="Robust z-score threshold for expression sample outlier flags.",
    )
    parser.add_argument(
        "--pct-lo",
        type=float,
        default=0.01,
        help="Lower percentile cutoff for expression sample outlier flags.",
    )
    parser.add_argument(
        "--pct-hi",
        type=float,
        default=0.99,
        help="Upper percentile cutoff for expression sample outlier flags.",
    )
    parser.add_argument(
        "--max-missing",
        type=float,
        default=0.10,
        help="Maximum allowed gene missingness rate in expression QC.",
    )
    parser.add_argument(
        "--min-var",
        type=float,
        default=1e-6,
        help="Minimum gene variance threshold in expression QC.",
    )
    parser.add_argument(
        "--top-n-var",
        type=int,
        default=-1,
        help="Keep top N genes by variance after filtering; use -1 for no cap.",
    )
    parser.add_argument(
        "--pca-n-components",
        type=int,
        default=5,
        help="Number of PCA components for expression diagnostics.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed used by PCA and deterministic QC operations.",
    )
    return parser.parse_args()


def build_expression_config(args: argparse.Namespace) -> ExpressionQCConfig:
    top_n_var = None if args.top_n_var is None or args.top_n_var < 0 else int(args.top_n_var)
    return ExpressionQCConfig(
        dedup_method=args.dedup_method,
        rz_thresh=float(args.rz_thresh),
        pct_lo=float(args.pct_lo),
        pct_hi=float(args.pct_hi),
        max_missing=float(args.max_missing),
        min_var=float(args.min_var),
        top_n_var=top_n_var,
        pca_n_components=int(args.pca_n_components),
        random_seed=int(args.random_seed),
    )


def ensure_output_dirs(processed_dir: Path, qc_dir: Path, fig_dir: Path) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)


def write_survival_outputs(surv_res: dict, qc_dir: Path, processed_dir: Path) -> None:
    surv_res["qc_surv_sample_no_dup"].to_parquet(processed_dir / "qc_surv_sample_no_dup.parquet", index=False)
    surv_res["missingness_raw"].to_frame("missing_rate").to_csv(qc_dir / "surv_missingness_raw.csv")
    surv_res["missingness_qc"].to_frame("missing_rate").to_csv(qc_dir / "surv_missingness_qc.csv")
    surv_res["contradiction_flags"].to_csv(qc_dir / "surv_contradictions.csv", index=True)


def write_clinical_outputs(clin_res: dict, qc_dir: Path, processed_dir: Path) -> None:
    clin_res["qc_sample_clin"].to_parquet(processed_dir / "qc_sample_clin.parquet", index=False)
    clin_res["missingness"].to_frame("missing_rate").to_csv(qc_dir / "clin_missingness.csv")
    clin_res["contradiction_flags"].to_csv(qc_dir / "clin_contradictions.csv", index=True)


def write_expression_outputs(expr_res: dict, processed_dir: Path) -> None:
    expr_res["expr_qc"].to_parquet(processed_dir / "expr_qc.parquet", index=True)
    expr_res["meta_1"].to_parquet(processed_dir / "expr_score_tiebreaker.parquet", index=False)
    expr_res["pca_df"].to_parquet(processed_dir / "expression_pca_scores.parquet", index=True)


def write_merge_outputs(merge_res: dict, processed_dir: Path) -> None:
    merge_res["merged"].to_parquet(processed_dir / "analysis_merged.parquet", index=False)
    pd.DataFrame({"patient_id": list(merge_res["common_ids"])}).to_csv(
        processed_dir / "common_patient_ids.csv", index=False
    )


def build_pipeline_summary(surv_res: dict, clin_res: dict, expr_res: dict, merge_res: dict) -> dict:
    return {
        "survival": surv_res["summary"],
        "clinical": clin_res["summary"],
        "expression": expr_res["summary"],
        "merge": merge_res["summary"],
    }


def write_pipeline_summary(summary: dict, qc_dir: Path) -> None:
    (qc_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2))


def print_run_summary(summary: dict, processed_dir: Path, qc_dir: Path) -> None:
    surv = summary["survival"]
    clin = summary["clinical"]
    expr = summary["expression"]
    mer = summary["merge"]
    print("QC pipeline completed.")
    print(
        f"Survival: raw patients={surv['patients_raw']} -> qc patients={surv['patients_qc']} "
        f"(contradictions={surv['patients_with_contradictions']})"
    )
    print(
        f"Clinical: raw patients={clin['patients_raw']} -> qc patients={clin['patients_qc']} "
        f"(contradictions={clin['patients_with_contradictions']})"
    )
    print(
        f"Expression: primary patients={expr['patients_primary_tumor']} "
        f"-> after dedup={expr['rows_after_dedup']} -> after outlier qc={expr['rows_after_outlier_qc']}"
    )
    print(
        f"Merged: common patients={mer['patients_common']} "
        f"final table shape=({mer['rows_final_merged']}, {mer['cols_final_merged']})"
    )
    print(f"Processed outputs: {processed_dir}")
    print(f"QC outputs: {qc_dir}")


def run_pipeline(
    processed_dir: Path | None = None,
    qc_dir: Path | None = None,
    fig_dir: Path | None = None,
    expr_cfg: ExpressionQCConfig | None = None,
    fail_on_surv_contradictions: bool = False,
    surv_path: Path | None = None,
    clin_path: Path | None = None,
    expr_path: Path | None = None,
) -> dict:
    paths = resolve_project_paths()
    processed_dir = (paths.root / "data" / "processed") if processed_dir is None else processed_dir
    qc_dir = (paths.root / "results" / "qc") if qc_dir is None else qc_dir
    fig_dir = (paths.root / "fig" / "qc") if fig_dir is None else fig_dir
    ensure_output_dirs(processed_dir, qc_dir, fig_dir)

    if surv_path is None and clin_path is None and expr_path is None:
        surv, clin, expr_raw = load_raw_tables(paths)
    else:
        default_paths = {
            "surv": paths.data_raw / "LUAD_survival.txt",
            "clin": paths.data_raw / "LUAD_clinicalMatrix",
            "expr": paths.data_raw / "HiSeqV2.gz",
        }
        surv_file = (surv_path or default_paths["surv"]).resolve()
        clin_file = (clin_path or default_paths["clin"]).resolve()
        expr_file = (expr_path or default_paths["expr"]).resolve()
        surv = pd.read_csv(surv_file, sep="\t", compression="infer")
        clin = pd.read_csv(clin_file, sep="\t", compression="infer")
        expr_raw = pd.read_csv(expr_file, sep="\t", compression="infer")

    surv_res = run_survival_qc(surv)
    if fail_on_surv_contradictions and surv_res["summary"]["patients_with_contradictions"] > 0:
        raise RuntimeError("Survival contradictions detected and fail-on-surv-contradictions is enabled.")

    clin_res = run_clinical_qc(clin)
    expr_res = run_expression_qc(expr_raw, cfg=expr_cfg or ExpressionQCConfig(), qc_dir=qc_dir, fig_dir=fig_dir)

    merge_res = run_merge_cohorts(
        surv_res["qc_surv_sample_no_dup"],
        clin_res["qc_sample_clin"],
        expr_res["expr_qc"],
    )

    write_survival_outputs(surv_res, qc_dir, processed_dir)
    write_clinical_outputs(clin_res, qc_dir, processed_dir)
    write_expression_outputs(expr_res, processed_dir)
    write_merge_outputs(merge_res, processed_dir)

    summary = build_pipeline_summary(surv_res, clin_res, expr_res, merge_res)
    write_pipeline_summary(summary, qc_dir)

    return {
        "surv_res": surv_res,
        "clin_res": clin_res,
        "expr_res": expr_res,
        "merge_res": merge_res,
        "summary": summary,
    }


def main() -> None:
    args = parse_args()
    expr_cfg = build_expression_config(args)
    paths = resolve_project_paths()

    processed_dir = (paths.root / args.out_processed).resolve()
    qc_dir = (paths.root / args.out_qc).resolve()
    fig_dir = (paths.root / args.out_fig).resolve()

    result = run_pipeline(
        processed_dir=processed_dir,
        qc_dir=qc_dir,
        fig_dir=fig_dir,
        expr_cfg=expr_cfg,
        fail_on_surv_contradictions=args.fail_on_surv_contradictions,
        surv_path=Path(args.surv_path).resolve() if args.surv_path else None,
        clin_path=Path(args.clin_path).resolve() if args.clin_path else None,
        expr_path=Path(args.expr_path).resolve() if args.expr_path else None,
    )
    print_run_summary(result["summary"], processed_dir, qc_dir)


if __name__ == "__main__":
    main()

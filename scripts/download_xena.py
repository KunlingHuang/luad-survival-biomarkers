#!/usr/bin/env python3
"""Download LUAD survival and expression datasets from UCSC Xena."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import requests
import yaml

NOTEBOOK_INPUTS = {
    "surv": "LUAD_survival.txt",
    "clin": "LUAD_clinicalMatrix",
    "expr": "HiSeqV2.gz",
}


def find_repo_root(start: Path) -> Path:
    cur = start.resolve()
    while cur != cur.parent:
        if (cur / ".git").exists():
            return cur
        cur = cur.parent
    raise SystemExit("Could not find repository root (.git). Run inside the repo.")


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)


def preview_table(path: Path, nrows: int) -> None:
    df = pd.read_table(path, compression="infer", nrows=nrows)
    print(f"{path.name}: shape={df.shape}")
    print(df.head(nrows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/xena_datasets.yml",
        help="Path to Xena dataset config YAML",
    )
    parser.add_argument(
        "--out-dir",
        default="data/raw",
        help="Directory to store downloaded files",
    )
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=0,
        help="If >0, preview the first N rows with pandas",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all datasets in config (default: only notebook-required files).",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    with config_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    datasets = config.get("xena", {}).get("datasets", {})
    if not datasets:
        raise SystemExit("No datasets found in config.")

    repo_root = find_repo_root(Path.cwd())
    out_dir = (repo_root / args.out_dir).resolve()
    if args.all:
        selected = datasets.items()
    else:
        required_names = set(NOTEBOOK_INPUTS.values())
        selected = [
            (key, meta)
            for key, meta in datasets.items()
            if (meta.get("name") or Path(meta.get("url", "")).name) in required_names
        ]
        found_names = {
            (meta.get("name") or Path(meta.get("url", "")).name)
            for _, meta in selected
        }
        missing = sorted(required_names - found_names)
        if missing:
            raise SystemExit(
                "Missing notebook-required datasets in config: " + ", ".join(missing)
            )

    for key, meta in selected:
        url = meta.get("url")
        name = meta.get("name") or Path(url).name
        if not url:
            raise SystemExit(f"Missing url for dataset: {key}")
        dest = out_dir / name
        print(f"Downloading {key} -> {dest}")
        download_file(url, dest)
        if args.preview_rows > 0:
            preview_table(dest, args.preview_rows)


if __name__ == "__main__":
    main()

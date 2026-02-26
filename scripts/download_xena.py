#!/usr/bin/env python3
"""Download LUAD survival and expression datasets from UCSC Xena."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import requests
import yaml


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
    args = parser.parse_args()

    config_path = Path(args.config)
    with config_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    datasets = config.get("xena", {}).get("datasets", {})
    if not datasets:
        raise SystemExit("No datasets found in config.")

    out_dir = Path(args.out_dir)
    for key, meta in datasets.items():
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

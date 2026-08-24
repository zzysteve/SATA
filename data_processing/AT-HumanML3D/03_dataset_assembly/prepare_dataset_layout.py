#!/usr/bin/env python3
"""Create final SATA dataset layouts without manual pair-path edits."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def ensure_new_destination(destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(
            f"refusing to overwrite existing destination: {destination}"
        )


def rewrite_dataset_prefix(pair_file: Path, source: str, destination: str) -> int:
    if not pair_file.is_file():
        return 0

    original = pair_file.read_text(encoding="utf-8")
    replacements = (
        (f"{source}/", f"{destination}/"),
        (f"{source}\\", f"{destination}\\"),
    )
    updated = original
    for old, new in replacements:
        updated = updated.replace(old, new)

    pair_file.write_text(updated, encoding="utf-8")
    return sum(original.count(old) for old, _ in replacements)


def clone_dataset(data_root: Path, source_name: str, destination_name: str) -> None:
    source = data_root / source_name
    destination = data_root / destination_name
    ensure_new_destination(destination)
    if not (source / "motion").is_dir():
        raise FileNotFoundError(f"source motion directory does not exist: {source}")

    shutil.copytree(source / "motion", destination / "motion")
    changed = 0
    for pair_file in (destination / "motion").rglob("pair.txt"):
        changed += rewrite_dataset_prefix(pair_file, source_name, destination_name)

    print(f"cloned dataset       : {source_name} -> {destination_name}")
    print(f"pair path replacements: {changed}")


def make_recon_dataset(
    data_root: Path, source_name: str, destination_name: str, split: str
) -> None:
    source_split = data_root / source_name / "motion" / "bvh" / split
    destination = data_root / destination_name
    destination_split = destination / "motion" / "bvh" / split

    ensure_new_destination(destination)
    if not source_split.is_dir():
        raise FileNotFoundError(f"source split does not exist: {source_split}")

    destination_split.parent.mkdir(parents=True)
    shutil.copytree(source_split, destination_split)
    count = sum(1 for _ in destination_split.rglob("*.bvh"))
    print(f"created recon dataset: {destination_name}")
    print(f"source split          : {source_name}/{split}")
    print(f"BVH files             : {count}")
    print("next: run preprocess_data.py with --wopair")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root containing datasets, normally SAME/data or the project data/.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    clone_parser = subparsers.add_parser(
        "clone", help="Copy motion/ and rewrite dataset prefixes in pair.txt files."
    )
    clone_parser.add_argument("--source", required=True)
    clone_parser.add_argument("--destination", required=True)

    recon_parser = subparsers.add_parser(
        "make-recon",
        help="Copy only the original split BVHs for a self-paired recon dataset.",
    )
    recon_parser.add_argument("--source", required=True)
    recon_parser.add_argument("--destination", required=True)
    recon_parser.add_argument("--split", choices=("train", "val", "test"), required=True)

    args = parser.parse_args()
    data_root = args.data_root.resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"data root does not exist: {data_root}")

    if args.command == "clone":
        clone_dataset(data_root, args.source, args.destination)
    else:
        make_recon_dataset(
            data_root, args.source, args.destination, args.split
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

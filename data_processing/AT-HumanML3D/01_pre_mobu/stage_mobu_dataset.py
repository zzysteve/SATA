#!/usr/bin/env python3
"""Stage one HumanML3D split for SAME's MotionBuilder retargeting script."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
import sys


def copy_tree(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(f"source directory does not exist: {source}")
    shutil.copytree(source, destination)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    parser = argparse.ArgumentParser(
        description="Stage a split and SAME character set for mobu_retarget.py."
    )
    parser.add_argument(
        "--same-data-dir",
        type=Path,
        required=True,
        help="SAME data directory, for example C:\\code\\SAME\\data",
    )
    parser.add_argument(
        "--split-source",
        type=Path,
        required=True,
        help="Directory containing split folders train/, val/, and test/.",
    )
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument(
        "--dataset-name",
        required=True,
        help="Output dataset name, e.g. AT-HumanML3D_mobu_train.",
    )
    parser.add_argument(
        "--character-dataset",
        required=True,
        help="Existing SAME dataset that supplies character/bvh and character/joint_pos.",
    )
    args = parser.parse_args()

    same_data_dir = args.same_data_dir.resolve()
    split_input = (args.split_source / args.split).resolve()
    character_input = (same_data_dir / args.character_dataset / "character").resolve()
    dataset_output = same_data_dir / args.dataset_name
    motion_output = dataset_output / "motion" / "bvh" / args.split
    character_output = dataset_output / "character"

    print(f"split input     : {split_input}")
    print(f"character input : {character_input}")
    print(f"dataset output  : {dataset_output}")

    if dataset_output.exists():
        raise FileExistsError(
            f"refusing to overwrite existing dataset: {dataset_output}"
        )
    if not split_input.is_dir():
        raise FileNotFoundError(f"split input does not exist: {split_input}")
    if not (character_input / "bvh").is_dir():
        raise FileNotFoundError(
            f"character BVH directory does not exist: {character_input / 'bvh'}"
        )
    if not (character_input / "joint_pos").is_dir():
        raise FileNotFoundError(
            "character joint_pos directory does not exist; run SAME "
            "preprocess/skel_list.py for the character dataset first"
        )

    motion_output.parent.mkdir(parents=True)
    copy_tree(split_input, motion_output)
    copy_tree(character_input, character_output)

    bvh_count = sum(1 for _ in motion_output.glob("*.bvh"))
    character_count = sum(1 for _ in (character_output / "joint_pos").glob("*.txt"))
    print(f"staged motion BVHs : {bvh_count}")
    print(f"staged characters  : {character_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

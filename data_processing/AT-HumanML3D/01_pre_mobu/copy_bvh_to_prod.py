#!/usr/bin/env python3
"""Group processed HumanML3D BVHs by the fixed train/val/test splits."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def read_ids(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--dest-dir", type=Path, required=True)
    args = parser.parse_args()

    source_dir = args.source_dir.resolve()
    splits_dir = args.splits_dir.resolve()
    destination = args.dest_dir.resolve()
    if not source_dir.is_dir():
        raise NotADirectoryError(source_dir)

    for split in ("train", "val", "test"):
        split_output = destination / split
        if split_output.exists():
            raise FileExistsError(f"refusing to overwrite {split_output}")
        split_output.mkdir(parents=True)

        copied = missing = 0
        for motion_id in read_ids(splits_dir / f"{split}.txt"):
            source = source_dir / f"{motion_id}.bvh"
            if not source.is_file():
                missing += 1
                continue
            shutil.copy2(source, split_output / source.name)
            copied += 1
        print(f"{split}: copied {copied}, missing {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

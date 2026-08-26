#!/usr/bin/env python3
"""Build the Ubuntu-to-Windows bundle used by the HumanML3D pipeline."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


SPLITS = ("train", "val", "test")
SCRIPT_FILES = (
    "batch_process_bvh2mobu.py",
    "configure_mobu_retarget.py",
    "copy_bvh_to_prod.py",
    "mapping_amass_mobu.csv",
    "normalize_first_tpose.py",
    "stage_mobu_dataset.py",
)


def read_ids(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create the portable HumanML3D Windows bundle."
    )
    parser.add_argument("--bvh-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source_dir = args.bvh_dir.resolve()
    output = args.output.resolve()
    script_dir = Path(__file__).resolve().parent
    splits_dir = script_dir / "splits"

    if not source_dir.is_dir():
        raise NotADirectoryError(f"BVH source directory not found: {source_dir}")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing bundle: {output}")

    (output / "scripts").mkdir(parents=True)
    (output / "splits").mkdir()
    (output / "input_bvh").mkdir()
    (output / "work" / "processed_bvh").mkdir(parents=True)
    (output / "work" / "prod").mkdir()
    (output / "return_to_ubuntu").mkdir()

    for name in SCRIPT_FILES:
        source = script_dir / name
        if not source.is_file():
            raise FileNotFoundError(f"bundle source file missing: {source}")
        shutil.copy2(source, output / "scripts" / name)
    shutil.copy2(script_dir / "README_WINDOWS.md", output / "README_WINDOWS.md")

    copied_ids: set[str] = set()
    for split in SPLITS:
        requested = read_ids(splits_dir / f"{split}.txt")
        selected = [
            motion_id
            for motion_id in requested
            if (source_dir / f"{motion_id}.bvh").is_file()
        ]
        (output / "splits" / f"{split}.txt").write_text(
            "".join(f"{motion_id}\n" for motion_id in selected),
            encoding="utf-8",
        )
        for motion_id in selected:
            if motion_id in copied_ids:
                continue
            source = source_dir / f"{motion_id}.bvh"
            shutil.copy2(source, output / "input_bvh" / source.name)
            copied_ids.add(motion_id)
        print(
            f"{split}: selected {len(selected)} of {len(requested)} split IDs"
        )

    print(f"bundle: {output}")
    print(f"unique BVHs copied: {len(copied_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Create a configured runtime copy of SAME's official mobu_retarget.py.

The upstream file is not vendored or modified in place.  This helper replaces
only the documented runtime assignments in a user-provided SAME checkout.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys


def replace_assignment(text: str, name: str, value: str) -> str:
    pattern = re.compile(rf"^{re.escape(name)}\s*=\s*.*$", re.MULTILINE)
    text, count = pattern.subn(f"{name} = {value}", text)
    if count != 1:
        raise ValueError(
            f"expected exactly one assignment for {name}, found {count}"
        )
    return text


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--same-data-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--iter-num", type=int, default=2)
    parser.add_argument("--merge-skel", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Set fresh_start=False and continue an existing output.",
    )
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    # Keep an ASCII junction/alias as written instead of resolving it back to
    # a Unicode target. MotionBuilder 2023's BVH exporter can fail on Unicode
    # output paths even though ordinary Python can read them.
    data_dir = Path(os.path.abspath(args.same_data_dir))
    if not source.is_file():
        parser.error(f"SAME mobu_retarget.py not found: {source}")
    if output.exists():
        parser.error(f"refusing to overwrite existing runner: {output}")
    if source == output:
        parser.error("--output must differ from --source")
    if not data_dir.is_dir():
        parser.error(f"SAME data directory not found: {data_dir}")
    if not (data_dir / args.dataset_name).is_dir():
        parser.error(
            f"staged dataset not found: {data_dir / args.dataset_name}"
        )
    if args.batch_size <= 0 or args.iter_num <= 0:
        parser.error("--batch-size and --iter-num must be positive")

    text = source.read_text(encoding="utf-8")
    replacements = {
        "DATA_DIR": repr(str(data_dir)),
        "DATA_NAME": repr(args.dataset_name),
        "batch_size": str(args.batch_size),
        "iter_num": str(args.iter_num),
        "merge_skel": repr(args.merge_skel),
        "fresh_start": repr(not args.resume),
    }
    for name, value in replacements.items():
        text = replace_assignment(text, name, value)

    banner = (
        "# Generated runtime copy; source remains in the user's SAME checkout.\n"
        f"# Source: {source}\n"
        f"# Dataset: {args.dataset_name}\n"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(banner + text, encoding="utf-8")

    print(f"source      : {source}")
    print(f"runner      : {output}")
    print(f"SAME data   : {data_dir}")
    print(f"dataset     : {args.dataset_name}")
    print(f"batch/iters : {args.batch_size}/{args.iter_num}")
    print(f"fresh_start : {not args.resume}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

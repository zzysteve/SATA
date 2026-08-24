#!/usr/bin/env python3
"""Normalize AMASS BVH root motion and replace frame 0 with a grounded T-pose.

1. Set the root OFFSET to (0, 0, 0).
2. Compute the zero-rotation skeleton's lowest Y value and place it on Y=0.
3. Translate every root position so frame 0 is at (0, grounded_height, 0).
4. Set every non-position channel in frame 0 to zero.

The script only uses the BVH text representation and has no third-party
dependencies.  It is intended to run before ``batch_process_bvh2mobu.py``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable


NODE_RE = re.compile(r"^(\s*)(ROOT|JOINT)\s+(\S+)\s*$")
END_SITE_RE = re.compile(r"^\s*End\s+Site\s*$", re.IGNORECASE)
OFFSET_RE = re.compile(
    r"^(\s*)OFFSET\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*$"
)
CHANNELS_RE = re.compile(r"^\s*CHANNELS\s+(\d+)\s+(.+?)\s*$")


@dataclass
class HeaderInfo:
    root_offset_line: int
    root_channels: list[str]
    grounded_height: float


def _find_motion_index(lines: list[str]) -> int:
    for index, line in enumerate(lines):
        if line.strip() == "MOTION":
            return index
    raise ValueError("missing MOTION section")


def _parse_header(lines: list[str], motion_index: int) -> HeaderInfo:
    """Parse hierarchy offsets while treating the root OFFSET as zero."""
    pending_node: str | None = None
    stack: list[tuple[str, float]] = []
    root_name: str | None = None
    root_offset_line: int | None = None
    root_channels: list[str] | None = None
    global_y_values: list[float] = []

    for index, line in enumerate(lines[:motion_index]):
        stripped = line.strip()
        node_match = NODE_RE.match(line)
        if node_match:
            kind = node_match.group(2)
            pending_node = node_match.group(3)
            if kind == "ROOT":
                if root_name is not None:
                    raise ValueError("multiple ROOT nodes")
                root_name = pending_node
            continue

        if END_SITE_RE.match(line):
            pending_node = "End Site"
            continue

        if stripped == "{":
            if pending_node is None:
                raise ValueError(f"opening brace without a node at line {index + 1}")
            parent_y = stack[-1][1] if stack else 0.0
            stack.append((pending_node, parent_y))
            pending_node = None
            continue

        if stripped == "}":
            if not stack:
                raise ValueError(f"unmatched closing brace at line {index + 1}")
            stack.pop()
            continue

        offset_match = OFFSET_RE.match(line)
        if offset_match:
            if not stack:
                raise ValueError(f"OFFSET outside a node at line {index + 1}")
            node_name, parent_y = stack[-1]
            offset_y = float(offset_match.group(3))
            if node_name == root_name and len(stack) == 1:
                root_offset_line = index
                node_y = 0.0
            else:
                node_y = parent_y + offset_y
            stack[-1] = (node_name, node_y)
            global_y_values.append(node_y)
            continue

        channels_match = CHANNELS_RE.match(line)
        if channels_match and stack and stack[-1][0] == root_name:
            count = int(channels_match.group(1))
            channels = channels_match.group(2).split()
            if len(channels) != count:
                raise ValueError(
                    f"root CHANNELS count mismatch at line {index + 1}: "
                    f"declared {count}, found {len(channels)}"
                )
            root_channels = channels

    if root_name is None or root_offset_line is None or root_channels is None:
        raise ValueError("incomplete ROOT declaration")
    if not global_y_values:
        raise ValueError("hierarchy contains no OFFSET values")

    grounded_height = -min(global_y_values)
    return HeaderInfo(
        root_offset_line=root_offset_line,
        root_channels=root_channels,
        grounded_height=grounded_height,
    )


def _motion_layout(lines: list[str], motion_index: int) -> tuple[int, int]:
    """Return the frame-count line and first frame line indices."""
    frames_index: int | None = None
    frame_time_index: int | None = None
    for index in range(motion_index + 1, min(len(lines), motion_index + 8)):
        stripped = lines[index].strip()
        if stripped.startswith("Frames:"):
            frames_index = index
        elif stripped.startswith("Frame Time:"):
            frame_time_index = index
            break
    if frames_index is None or frame_time_index is None:
        raise ValueError("missing Frames/Frame Time metadata")
    return frames_index, frame_time_index + 1


def normalize_text(text: str) -> tuple[str, int, float]:
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    motion_index = _find_motion_index(lines)
    header = _parse_header(lines, motion_index)
    frames_index, first_frame_index = _motion_layout(lines, motion_index)

    try:
        declared_frames = int(lines[frames_index].split(":", 1)[1].strip())
    except (IndexError, ValueError) as exc:
        raise ValueError("invalid Frames value") from exc

    frame_indices = [
        index
        for index in range(first_frame_index, len(lines))
        if lines[index].strip()
    ]
    if len(frame_indices) != declared_frames:
        raise ValueError(
            f"frame count mismatch: declared {declared_frames}, found {len(frame_indices)}"
        )
    if not frame_indices:
        raise ValueError("BVH has no motion frames")

    root_channel_index = {
        channel.lower(): index for index, channel in enumerate(header.root_channels)
    }
    required = ("xposition", "yposition", "zposition")
    if any(name not in root_channel_index for name in required):
        raise ValueError(
            "root CHANNELS must contain Xposition, Yposition, and Zposition"
        )
    x_index = root_channel_index["xposition"]
    y_index = root_channel_index["yposition"]
    z_index = root_channel_index["zposition"]

    first_values = lines[frame_indices[0]].split()
    try:
        first_x = float(first_values[x_index])
        first_y = float(first_values[y_index])
        first_z = float(first_values[z_index])
    except (IndexError, ValueError) as exc:
        raise ValueError("invalid first motion frame") from exc

    root_offset_match = OFFSET_RE.match(lines[header.root_offset_line])
    assert root_offset_match is not None
    indent = root_offset_match.group(1)
    lines[header.root_offset_line] = (
        f"{indent}OFFSET 0.000000 0.000000 0.000000"
    )

    expected_columns = len(first_values)
    for ordinal, index in enumerate(frame_indices):
        values = lines[index].split()
        if len(values) != expected_columns:
            raise ValueError(
                f"inconsistent motion columns at frame {ordinal}: "
                f"expected {expected_columns}, found {len(values)}"
            )
        try:
            x = float(values[x_index]) - first_x
            y = float(values[y_index]) + header.grounded_height - first_y
            z = float(values[z_index]) - first_z
        except ValueError as exc:
            raise ValueError(f"non-numeric motion value at frame {ordinal}") from exc

        if ordinal == 0:
            values = ["0.000000"] * len(values)
            x, y, z = 0.0, header.grounded_height, 0.0

        values[x_index] = f"{x:.6f}"
        values[y_index] = f"{y:.6f}"
        values[z_index] = f"{z:.6f}"
        lines[index] = " ".join(values)

    return newline.join(lines) + newline, declared_frames, header.grounded_height


def process_file(path: Path, backup: bool) -> tuple[bool, str]:
    original = path.read_text(encoding="utf-8", errors="strict")
    normalized, frames, height = normalize_text(original)
    if normalized == original:
        return False, f"already normalized ({frames} frames, root_y={height:.6f})"

    if backup:
        backup_path = path.with_suffix(path.suffix + ".bak")
        if not backup_path.exists():
            backup_path.write_text(original, encoding="utf-8")
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(normalized)
    return True, f"{frames} frames, root_y={height:.6f}"


def iter_bvh_files(directory: Path, recursive: bool) -> Iterable[Path]:
    pattern = "**/*.bvh" if recursive else "*.bvh"
    return sorted(directory.glob(pattern))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True, help="Directory of BVH files")
    parser.add_argument(
        "--recursive", action="store_true", help="Process BVH files recursively"
    )
    parser.add_argument(
        "--no-backup", action="store_true", help="Do not create .bvh.bak files"
    )
    args = parser.parse_args()

    if not args.dir.is_dir():
        parser.error(f"directory not found: {args.dir}")

    files = list(iter_bvh_files(args.dir, args.recursive))
    if not files:
        print(f"[INFO] no BVH files found in {args.dir}")
        return 0

    changed = 0
    failed = 0
    for path in files:
        try:
            did_change, message = process_file(path, backup=not args.no_backup)
            changed += int(did_change)
            state = "OK" if did_change else "SKIP"
            print(f"[{state}] {path.name}: {message}")
        except (OSError, UnicodeError, ValueError) as exc:
            failed += 1
            print(f"[ERROR] {path.name}: {exc}")

    print(f"Done. total={len(files)}, changed={changed}, failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

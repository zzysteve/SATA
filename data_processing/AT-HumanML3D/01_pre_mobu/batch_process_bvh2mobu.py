#!/usr/bin/env python3
"""
Batch convert left_hand and right_hand joints into End Sites for BVH files.

What it does per file:
 1) In HIERARCHY: Replace the entire JOINT block of `left_hand` and `right_hand`
    with an `End Site` whose OFFSET equals the joint's original OFFSET.
 2) In MOTION: Remove the 3 rotation-channel columns for each hand joint (total 6 columns)
    from every frame to keep channel alignment consistent.
    3) Optionally rename joints using a mapping CSV (e.g., mapping_amass_mobu.csv) after the hand conversion.

Safety:
 - By default modifies files in-place but writes a .bak backup alongside.
 - Skips files that don't contain the target joints.

Usage:
  python SAME/batch_make_hand_end_site.py
    python SAME/batch_make_hand_end_site.py --dir SAME/bvh_processed --no-backup
    python SAME/batch_make_hand_end_site.py --mapping SAME/mapping_amass_mobu.csv

Notes:
 - Assumes BVH channel order is standard preorder traversal and that both hands have
   CHANNELS 3 (Zrotation Yrotation Xrotation). Root has 6 channels.
 - If only one of the hands exists, only that one is processed; motion columns removed accordingly.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import List, Tuple, Optional, Dict


JOINT_RE = re.compile(r"^\s*JOINT\s+(\S+)\s*$")
ROOT_RE = re.compile(r"^\s*ROOT\s+(\S+)\s*$")
CHANNELS_RE = re.compile(r"^\s*CHANNELS\s+(\d+)\s+(.*)$")
OFFSET_RE = re.compile(r"^\s*OFFSET\s+([-\d\.Ee+]+)\s+([-\d\.Ee+]+)\s+([-\d\.Ee+]+)\s*$")


def find_joint_block(lines: List[str], joint_name: str) -> Optional[Tuple[int, int, str, Tuple[float, float, float]]]:
    """Find JOINT <joint_name> block and return (start_idx, end_idx_exclusive, indent, offset).

    Returns None if not found.
    """
    n = len(lines)
    i = 0
    while i < n:
        m = JOINT_RE.match(lines[i])
        if m and m.group(1) == joint_name:
            # Record indent as leading whitespace of this line
            indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
            # The block starts at this line; next line should be '{'
            # Expect next non-empty line to be '{'
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j >= n or '{' not in lines[j]:
                return None
            start = i
            # Enter block: set brace=1 from this '{'
            k = j + 1
            brace = 1
            # Capture the first OFFSET inside the block
            offset_vals: Optional[Tuple[float, float, float]] = None
            while k < n and brace > 0:
                line = lines[k]
                moff = OFFSET_RE.match(line)
                if moff and offset_vals is None:
                    try:
                        offset_vals = (float(moff.group(1)), float(moff.group(2)), float(moff.group(3)))
                    except Exception:
                        pass
                brace += line.count('{')
                brace -= line.count('}')
                k += 1
            if brace == 0:
                end_excl = k
                if offset_vals is None:
                    offset_vals = (0.0, 0.0, 0.0)
                return start, end_excl, indent, offset_vals
            return None
        i += 1
    return None


def build_channel_index(lines: List[str]) -> Tuple[List[Tuple[str, int]], Dict[str, int]]:
    """Parse header HIERARCHY part and return:
       - ordered list of (node_name, channel_count)
       - mapping node_name -> start column index in MOTION frames
    """
    ordered: List[Tuple[str, int]] = []
    name_stack: List[str] = []
    # Track whether we're inside an End Site block to avoid popping name_stack for its '}'
    in_end_site = False
    end_site_brace = 0
    idx_map: Dict[str, int] = {}
    running = 0
    for line in lines:
        if line.strip() == 'MOTION':
            break
        mroot = ROOT_RE.match(line)
        if mroot:
            name_stack.append(mroot.group(1))
            continue
        mjoint = JOINT_RE.match(line)
        if mjoint:
            name_stack.append(mjoint.group(1))
            continue
        if 'End Site' in line:
            in_end_site = True
            # end site block starts when we see its '{'
            continue
        if '{' in line:
            if in_end_site:
                end_site_brace += line.count('{')
        if '}' in line:
            if in_end_site:
                end_site_brace -= line.count('}')
                if end_site_brace <= 0:
                    in_end_site = False
            else:
                if name_stack:
                    name_stack.pop()
            continue
        mch = CHANNELS_RE.match(line)
        if mch and name_stack:
            cnt = int(mch.group(1))
            node = name_stack[-1]
            ordered.append((node, cnt))
            idx_map[node] = running
            running += cnt
    return ordered, idx_map


def remove_columns_from_frame(frame_line: str, remove_spans: List[Tuple[int, int]]) -> str:
    """Remove [start, end) column spans from a single MOTION frame line.
    Assumes columns are space-separated floats.
    """
    cols = frame_line.strip().split()
    if not cols:
        return frame_line
    # Remove in descending order of start to avoid index shifts
    for start, end in sorted(remove_spans, key=lambda x: x[0], reverse=True):
        if start < 0 or end > len(cols) or start >= end:
            continue
        del cols[start:end]
    return ' '.join(cols) + '\n'


def process_one_bvh(path: Path, write_backup: bool = True) -> Tuple[bool, str]:
    """Process one BVH file. Returns (changed, message)."""
    text = path.read_text(encoding='utf-8', errors='ignore')
    lines = text.splitlines(keepends=True)

    # Quick split header/motion
    try:
        motion_idx = next(i for i, ln in enumerate(lines) if ln.strip() == 'MOTION')
    except StopIteration:
        return False, 'No MOTION section'

    header_lines = lines[:motion_idx]
    footer_lines = lines[motion_idx:]  # includes 'MOTION' onwards

    # Build channel indices before edit
    ordered, idx_map = build_channel_index(lines)

    # Find joint blocks and offsets
    lh_block = find_joint_block(lines[:motion_idx], 'left_hand')
    rh_block = find_joint_block(lines[:motion_idx], 'right_hand')

    if not lh_block and not rh_block:
        return False, 'No left_hand/right_hand found'

    # Prepare header edits: replace joint blocks with End Site blocks
    # We'll build a new header by applying replacements from bottom to top
    replacements: List[Tuple[int, int, List[str]]] = []
    remove_spans: List[Tuple[int, int]] = []  # spans to remove from motion frames

    if lh_block:
        start, end, indent, offset = lh_block
        end_site = [
            f"{indent}End Site\n",
            f"{indent}{{\n",
            f"{indent}\tOFFSET {offset[0]:.6f} {offset[1]:.6f} {offset[2]:.6f}\n",
            f"{indent}}}\n",
        ]
        replacements.append((start, end, end_site))
        if 'left_hand' in idx_map:
            s = idx_map['left_hand']
            remove_spans.append((s, s + 3))

    if rh_block:
        start, end, indent, offset = rh_block
        end_site = [
            f"{indent}End Site\n",
            f"{indent}{{\n",
            f"{indent}\tOFFSET {offset[0]:.6f} {offset[1]:.6f} {offset[2]:.6f}\n",
            f"{indent}}}\n",
        ]
        replacements.append((start, end, end_site))
        if 'right_hand' in idx_map:
            s = idx_map['right_hand']
            remove_spans.append((s, s + 3))

    # Apply header replacements from bottom to top to preserve indices
    header = lines[:motion_idx]
    for start, end, new_block in sorted(replacements, key=lambda x: x[0], reverse=True):
        header[start:end] = new_block

    # Compose new lines with modified header (renaming may apply later)
    new_lines = header + lines[motion_idx:motion_idx + 1]  # include 'MOTION' line

    # Next two lines should be 'Frames:' and 'Frame Time:'; keep as-is
    i = motion_idx + 1
    if i < len(lines):
        new_lines.append(lines[i])
        i += 1
    if i < len(lines):
        new_lines.append(lines[i])
        i += 1

    # Process frame lines
    # Ensure remove_spans are valid and merge if overlapping after sort
    if remove_spans:
        remove_spans = sorted(remove_spans)
        # convert to non-overlapping merged list
        merged: List[Tuple[int, int]] = []
        for s, e in remove_spans:
            if not merged or s > merged[-1][1]:
                merged.append((s, e))
            else:
                prev_s, prev_e = merged[-1]
                merged[-1] = (prev_s, max(prev_e, e))
        remove_spans = merged

    changed_frames = 0
    total_frames = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            new_lines.append(line)
            i += 1
            continue
        # Heuristic: a motion frame line should start with a float number
        # We'll attempt removal regardless; if parsing fails, keep original
        total_frames += 1
        try:
            new_line = remove_columns_from_frame(line, remove_spans)
            new_lines.append(new_line)
            if new_line != line:
                changed_frames += 1
        except Exception:
            new_lines.append(line)
        i += 1

    new_text = ''.join(new_lines)
    if new_text == text:
        return False, 'No changes applied'

    if write_backup:
        bak = path.with_suffix(path.suffix + '.bak')
        if not bak.exists():
            bak.write_text(text, encoding='utf-8')
    path.write_text(new_text, encoding='utf-8')
    return True, f'Updated header and removed {sum(e-s for s, e in remove_spans)} columns per frame ({changed_frames}/{total_frames} frames modified)'


def apply_name_mapping_to_header(file_path: Path, mapping: Dict[str, str]) -> Tuple[bool, str]:
    """Post-process a BVH to rename ROOT/JOINT names per mapping in header only."""
    text = file_path.read_text(encoding='utf-8', errors='ignore')
    lines = text.splitlines(keepends=True)

    try:
        motion_idx = next(i for i, ln in enumerate(lines) if ln.strip() == 'MOTION')
    except StopIteration:
        return False, 'No MOTION section'

    changed = False
    for i in range(0, motion_idx):
        m = ROOT_RE.match(lines[i])
        if m:
            name = m.group(1)
            if name in mapping:
                indent = lines[i][: lines[i].find('R')]
                lines[i] = f"{indent}ROOT {mapping[name]}\n"
                changed = True
            continue
        m = JOINT_RE.match(lines[i])
        if m:
            name = m.group(1)
            if name in mapping:
                indent = lines[i][: lines[i].find('J')]
                lines[i] = f"{indent}JOINT {mapping[name]}\n"
                changed = True
            continue

    if not changed:
        return False, 'No joint names matched mapping'

    file_path.write_text(''.join(lines), encoding='utf-8')
    return True, 'Renamed joints per mapping'


def load_mapping_csv(path: Path) -> Dict[str, str]:
    mp: Dict[str, str] = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        parts = s.split(',')
        if len(parts) < 2:
            continue
        old = parts[0].strip()
        new = parts[1].strip()
        if old and new:
            mp[old] = new
    return mp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', type=str, default=str(Path(__file__).resolve().parent / 'bvh_processed'),
                    help='Directory containing BVH files (default: SAME/bvh_processed)')
    ap.add_argument('--no-backup', action='store_true', help='Do not write .bak backup files')
    ap.add_argument('--mapping', type=str, default=None,
                    help='CSV file mapping old_name,new_name for joint renaming (applies after hand conversion)')
    ap.add_argument('--no-rename', action='store_true', help='Disable renaming even if mapping is provided or found')
    args = ap.parse_args()

    root = Path(args.dir)
    if not root.is_dir():
        print(f'[ERROR] Directory not found: {root}')
        return 2

    bvh_files = sorted(root.glob('*.bvh'))
    if not bvh_files:
        print('[INFO] No .bvh files found')
        return 0

    total = 0
    changed = 0
    skipped = 0
    for p in bvh_files:
        total += 1
        ok, msg = process_one_bvh(p, write_backup=not args.no_backup)
        if ok:
            changed += 1
            print(f'[OK] {p.name}: {msg}')
        else:
            skipped += 1
            print(f'[SKIP] {p.name}: {msg}')

    # Optional renaming pass
    mapping_path: Optional[Path] = None
    if not args.no_rename:
        if args.mapping:
            mapping_path = Path(args.mapping)
        else:
            # default to SAME/mapping_amass_mobu.csv near this script
            candidate = Path(__file__).resolve().parent / 'mapping_amass_mobu.csv'
            if candidate.exists():
                mapping_path = candidate
        if mapping_path and mapping_path.exists():
            mp = load_mapping_csv(mapping_path)
            rename_changed = 0
            rename_skipped = 0
            for p in bvh_files:
                ok, rmsg = apply_name_mapping_to_header(p, mp)
                if ok:
                    rename_changed += 1
                    print(f'[RENAMED] {p.name}: {rmsg}')
                else:
                    rename_skipped += 1
                    print(f'[RENAME-SKIP] {p.name}: {rmsg}')
            print(f'\nRename pass: changed={rename_changed}, skipped={rename_skipped}, mapping={mapping_path}')
        else:
            if args.mapping:
                print(f'[WARN] Mapping file not found: {args.mapping} (rename skipped)')
            else:
                print('[INFO] No mapping file provided or found; rename skipped')

    print(f'\nDone. total={total}, changed={changed}, skipped={skipped}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

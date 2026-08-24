#!/usr/bin/env python3
"""Build the fixed AT-AniMo4D BVH splits from SATA-exported raw BVHs."""

from __future__ import annotations

import argparse
import csv
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fairmotion.core.motion import Joint, Pose
from fairmotion.data import bvh
from fairmotion.ops import conversions
from sata.utils.bvh2joint_data import joint_list_animo_v1
from tqdm import tqdm


EXPECTED_ROOT = "def_c_root_joint"
FOOT_END_SITES = (
    "def_frontFoot_joint.L_End",
    "def_frontFoot_joint.R_End",
    "def_rearFoot_joint.L_End",
    "def_rearFoot_joint.R_End",
)


@dataclass(frozen=True)
class ManifestRow:
    split: str
    output_bvh: str
    source_bvh: str


def read_manifest(path: Path, selected_splits: set[str]) -> list[ManifestRow]:
    rows: list[ManifestRow] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["split", "output_bvh", "source_bvh"]:
            raise ValueError(f"unexpected manifest columns: {reader.fieldnames}")
        for raw in reader:
            row = ManifestRow(**raw)
            if row.split in selected_splits:
                rows.append(row)

    outputs = [row.output_bvh for row in rows]
    sources = [row.source_bvh for row in rows]
    if len(outputs) != len(set(outputs)):
        raise ValueError("manifest contains duplicate output BVH names")
    if len(sources) != len(set(sources)):
        raise ValueError("manifest contains duplicate source BVH names")
    return rows


def index_raw_bvhs(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    duplicates: list[str] = []
    for path in tqdm(root.rglob("*.bvh"), desc="Indexing raw BVHs"):
        previous = index.setdefault(path.name, path)
        if previous != path:
            duplicates.append(path.name)
    if duplicates:
        sample = ", ".join(sorted(set(duplicates))[:5])
        raise ValueError(f"raw BVH basenames are not unique; examples: {sample}")
    return index


def ancestors(skeleton, joint_name: str) -> list[str]:
    result: list[str] = []
    joint = skeleton.get_joint(joint_name)
    while joint is not None:
        result.append(joint.name)
        joint = joint.parent_joint
    return result


def joints_to_keep(skeleton, target_names: list[str]) -> set[str]:
    result: set[str] = set()
    available = {joint.name for joint in skeleton.joints}
    for name in target_names:
        if name in available:
            result.update(ancestors(skeleton, name))
    return result


def removal_order(skeleton, keep: set[str]) -> list[str]:
    def depth(name: str) -> int:
        value = 0
        joint = skeleton.get_joint(name)
        while joint.parent_joint is not None:
            value += 1
            joint = joint.parent_joint
        return value

    names = [joint.name for joint in skeleton.joints if joint.name not in keep]
    return sorted(names, key=depth, reverse=True)


def removed_child_offsets(skeleton, keep: set[str], remove: list[str]) -> dict[str, list[np.ndarray]]:
    remove_set = set(remove)
    offsets: dict[str, list[np.ndarray]] = {}
    for name in keep:
        joint = skeleton.get_joint(name)
        if joint is None:
            continue
        values = [
            child.xform_from_parent_joint[:3, 3].copy()
            for child in joint.child_joints
            if child.name in remove_set
        ]
        if values:
            offsets[name] = values
    return offsets


def add_end_sites(motion, offsets: dict[str, list[np.ndarray]]) -> None:
    skeleton = motion.skel
    existing = {joint.name for joint in skeleton.joints}
    leaves = [
        joint.name
        for joint in list(skeleton.joints)
        if not joint.name.endswith("_End")
        and not joint.child_joints
        and f"{joint.name}_End" not in existing
    ]

    for name in leaves:
        leaf = skeleton.get_joint(name)
        leaf.index_child_joint.clear()
        if name in offsets:
            offset = np.mean(offsets[name], axis=0)
        else:
            parent_offset = leaf.xform_from_parent_joint[:3, 3]
            norm = np.linalg.norm(parent_offset)
            offset = (
                parent_offset * 0.1
                if norm > 1e-6
                else np.array([0.0, 0.1, 0.0])
            )
        end_joint = Joint(name=f"{name}_End")
        end_joint.info["dof"] = 0
        end_joint.info["bvh_channels"] = []
        end_joint.xform_from_parent_joint = conversions.p2T(offset)
        skeleton.add_joint(end_joint, leaf)


def rotation_matrix(axis: str, angle_degrees: float) -> np.ndarray:
    angle = np.deg2rad(angle_degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    if axis == "x":
        rotation = np.array(
            [[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]]
        )
    elif axis == "y":
        rotation = np.array(
            [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]]
        )
    else:
        raise ValueError(f"unsupported rotation axis: {axis}")
    transform = np.eye(4)
    transform[:3, :3] = rotation
    return transform


def rotate_root(motion, axis: str, angle_degrees: float) -> None:
    transform = rotation_matrix(axis, angle_degrees)
    for pose in motion.poses:
        pose.data[0] = transform @ pose.data[0]


def insert_reference_frame(motion) -> None:
    reference = Pose(motion.skel, data=None)
    reference.data[0] = rotation_matrix("x", -90) @ reference.data[0]
    motion.poses.insert(0, reference)


def ground_reference_frame(motion) -> None:
    names = [
        name for name in FOOT_END_SITES if motion.skel.get_joint(name) is not None
    ]
    if not names:
        return
    reference = motion.poses[0]
    minimum_y = min(
        reference.get_transform(name, local=False)[1, 3] for name in names
    )
    reference.data[0][1, 3] -= minimum_y


def scale_motion(motion, factor: float) -> None:
    for joint in motion.skel.joints:
        joint.xform_from_parent_joint[:3, 3] *= factor
    for pose in motion.poses:
        pose.data[0][:3, 3] *= factor


def convert_bvh(
    source: Path,
    destination: Path,
    target_joint_names: list[str],
    min_frames: int,
    scale: float,
) -> None:
    motion = bvh.load(str(source))
    skeleton = motion.skel
    root = skeleton.root_joint
    if root is None or root.name != EXPECTED_ROOT:
        actual = root.name if root else "None"
        raise ValueError(f"expected root {EXPECTED_ROOT}, found {actual}")
    if len(motion.poses) < min_frames:
        raise ValueError(f"motion has {len(motion.poses)} frames; minimum is {min_frames}")

    keep = joints_to_keep(skeleton, target_joint_names)
    if not keep:
        raise ValueError("none of the target joints is present")
    remove = removal_order(skeleton, keep)
    offsets = removed_child_offsets(skeleton, keep, remove)
    for name in remove:
        try:
            motion.remove_joint_and_childs(name)
        except Exception:
            # Some fairmotion versions leave stale child indices while a
            # branch is removed. The later leaf cleanup handles those entries.
            pass

    add_end_sites(motion, offsets)
    rotate_root(motion, "x", -90)
    rotate_root(motion, "y", -90)
    insert_reference_frame(motion)
    ground_reference_frame(motion)
    scale_motion(motion, scale)

    destination.parent.mkdir(parents=True, exist_ok=True)
    bvh.save(motion, str(destination))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-bvh-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).with_name("manifest.csv"),
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val", "test"),
        default=("train", "val", "test"),
    )
    parser.add_argument("--min-frames", type=int, default=8)
    parser.add_argument("--scale", type=float, default=100.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    rows = read_manifest(args.manifest, set(args.splits))

    raw_index = index_raw_bvhs(args.raw_bvh_root.resolve())
    missing = sorted({row.source_bvh for row in rows} - raw_index.keys())
    if missing:
        examples = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} manifest sources are missing; examples: {examples}"
        )

    target_joint_names = joint_list_animo_v1
    failures: list[tuple[ManifestRow, str]] = []
    written = skipped = 0

    for row in tqdm(rows, desc="Preparing AT-AniMo4D"):
        destination = (
            args.output_root.resolve()
            / f"AT-AniMo4D_{row.split}_recon"
            / "motion"
            / "bvh"
            / row.split
            / row.output_bvh
        )
        if destination.exists() and not args.force:
            skipped += 1
            continue
        try:
            convert_bvh(
                raw_index[row.source_bvh],
                destination,
                target_joint_names,
                args.min_frames,
                args.scale,
            )
            written += 1
        except Exception as error:
            failures.append((row, f"{error}\n{traceback.format_exc()}"))

    log_dir = args.output_root.resolve() / "AT-AniMo4D_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    failure_log = log_dir / "prepare_bvh_failures.tsv"
    with failure_log.open("w", encoding="utf-8") as handle:
        for row, message in failures:
            compact = message.replace("\t", " ").replace("\n", "\\n")
            handle.write(
                f"{row.split}\t{row.output_bvh}\t{row.source_bvh}\t{compact}\n"
            )

    print(f"manifest rows : {len(rows)}")
    print(f"written       : {written}")
    print(f"already exist : {skipped}")
    print(f"failed        : {len(failures)}")
    print(f"failure log   : {failure_log}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

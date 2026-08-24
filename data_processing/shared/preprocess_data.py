#!/usr/bin/env python3
"""Convert SATA BVH datasets to graph states and joint-text features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from fairmotion.data import bvh
from fairmotion.ops import motion as motion_ops
from sata.conversions.motion_to_graph import motion_2_states
from sata.utils.bvh2joint import (
    AnimalJointProcessorSimpleFast,
    JointTextProcessor,
    TextEncoder,
)
from sata.utils.motion_utils import motion_normalize_h2s
from tqdm import tqdm


MOTION_KEYS = ("lo", "go", "qb", "edges", "q", "p", "r", "pv", "qv", "pprev", "c")
STAT_KEYS = ("lo", "go", "q", "p", "r", "pv", "qv", "pprev")


def parse_pair_path(raw: str, dataset_name: str) -> Path:
    path = Path(raw.replace("\\", "/"))
    parts = list(path.parts)
    for index in range(len(parts) - 1):
        if parts[index : index + 2] == ["motion", "bvh"]:
            parts = parts[index + 2 :]
            break
    else:
        if parts and parts[0] == dataset_name:
            parts.pop(0)
    if not parts:
        raise ValueError(f"invalid BVH path in pair file: {raw}")
    return Path(*parts)


def read_source_pairs(bvh_root: Path, dataset_name: str) -> list[tuple[Path, Path]]:
    pair_path = bvh_root / "pair.txt"
    if not pair_path.is_file():
        raise FileNotFoundError(f"paired dataset is missing {pair_path}")

    pairs: list[tuple[Path, Path]] = []
    for line_number, line in enumerate(
        pair_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4:
            raise ValueError(f"{pair_path}:{line_number}: expected four comma fields")
        pairs.append(
            (
                parse_pair_path(fields[2], dataset_name),
                parse_pair_path(fields[3], dataset_name),
            )
        )
    return pairs


def self_pairs(bvh_root: Path) -> list[tuple[Path, Path]]:
    paths = sorted(path.relative_to(bvh_root) for path in bvh_root.rglob("*.bvh"))
    return [(path, path) for path in paths]


def output_path(relative_bvh: Path, self_pair: bool) -> Path:
    if self_pair:
        return relative_bvh.with_suffix(".npz")
    return Path(f"{relative_bvh}.npz")


def save_motion_state(motion, destination: Path) -> None:
    skel_state, pose_state = motion_2_states(motion)
    values = (*skel_state, *pose_state)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **dict(zip(MOTION_KEYS, values)))


def save_text_state(motion, destination: Path, processor, encoder) -> None:
    features = [
        encoder.encode(processor.get_text(joint.name, mode="descriptive"))
        for joint in motion.skel.joints
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        tf=torch.cat(features, dim=0).cpu().numpy(),
    )


def process_motion(
    source: Path,
    motion_destination: Path,
    text_destination: Path,
    save_mode: str,
    min_frames: int,
    processor,
    encoder,
) -> None:
    need_motion = save_mode in {"all", "motion"} and not motion_destination.is_file()
    need_text = save_mode in {"all", "text"} and not text_destination.is_file()
    if not need_motion and not need_text:
        return

    motion = bvh.load(str(source), ignore_root_skel=True, ee_as_joint=True)
    motion = motion_ops.resample(motion, fps=20)
    motion, _ = motion_normalize_h2s(motion, False)
    if motion.num_frames() < min_frames:
        raise ValueError(
            f"motion has {motion.num_frames()} frames after resampling; "
            f"minimum is {min_frames}"
        )

    if need_motion:
        save_motion_state(motion, motion_destination)
    if need_text:
        save_text_state(motion, text_destination, processor, encoder)


def combine_statistics(
    count: int,
    mean: np.ndarray | None,
    m2: np.ndarray | None,
    values: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray]:
    values = values.reshape(-1, values.shape[-1]).astype(np.float64)
    batch_count = values.shape[0]
    batch_mean = values.mean(axis=0)
    batch_m2 = np.square(values - batch_mean).sum(axis=0)
    if count == 0:
        return batch_count, batch_mean, batch_m2

    total = count + batch_count
    delta = batch_mean - mean
    new_mean = mean + delta * batch_count / total
    new_m2 = m2 + batch_m2 + np.square(delta) * count * batch_count / total
    return total, new_mean, new_m2


def compute_statistics(processed_root: Path, relative_paths: set[Path]) -> None:
    accumulators: dict[str, tuple[int, np.ndarray | None, np.ndarray | None]] = {
        key: (0, None, None) for key in STAT_KEYS
    }
    for relative in tqdm(sorted(relative_paths), desc="Computing statistics"):
        with np.load(processed_root / relative) as values:
            for key in STAT_KEYS:
                accumulators[key] = combine_statistics(
                    *accumulators[key], values[key]
                )

    result: dict[str, torch.Tensor] = {}
    for key, (count, mean, m2) in accumulators.items():
        if count == 0:
            raise ValueError(f"no values available for statistics key {key}")
        result[f"{key}_m"] = torch.tensor(mean, dtype=torch.float32)
        result[f"{key}_s"] = torch.tensor(
            np.sqrt(m2 / count), dtype=torch.float32
        )
    torch.save(result, processed_root / "ms_dict.pt")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--data", required=True, help="Dataset directory name.")
    parser.add_argument("--self-pair", action="store_true")
    parser.add_argument(
        "--datatype", choices=("humanml3d", "animo"), required=True
    )
    parser.add_argument(
        "--save-mode", choices=("all", "motion", "text"), default="all"
    )
    parser.add_argument("--min-frames", type=int, default=8)
    parser.add_argument("--compute-statistics", action="store_true")
    args = parser.parse_args()

    dataset = args.data_root.resolve() / args.data
    bvh_root = dataset / "motion" / "bvh"
    processed_root = dataset / "motion" / "processed"
    text_root = dataset / "motion" / "joint_text_features"
    if not bvh_root.is_dir():
        raise FileNotFoundError(f"BVH directory does not exist: {bvh_root}")

    pairs = (
        self_pairs(bvh_root)
        if args.self_pair
        else read_source_pairs(bvh_root, args.data)
    )
    processor = (
        JointTextProcessor()
        if args.datatype == "humanml3d"
        else AnimalJointProcessorSimpleFast()
    )
    encoder = TextEncoder() if args.save_mode in {"all", "text"} else None

    processed_root.mkdir(parents=True, exist_ok=True)
    valid_pairs: list[tuple[Path, Path]] = []
    failed: set[Path] = set()
    unique_sources = sorted({path for pair in pairs for path in pair})
    output_by_source = {
        source: output_path(source, args.self_pair) for source in unique_sources
    }

    for relative in tqdm(unique_sources, desc="Preprocessing BVHs"):
        output = output_by_source[relative]
        try:
            process_motion(
                bvh_root / relative,
                processed_root / output,
                text_root / output,
                args.save_mode,
                args.min_frames,
                processor,
                encoder,
            )
        except Exception as error:
            failed.add(relative)
            print(f"ERROR: {relative}: {error}")

    for source, target in pairs:
        if source not in failed and target not in failed:
            valid_pairs.append((output_by_source[source], output_by_source[target]))

    pair_path = processed_root / "pair.txt"
    pair_path.write_text(
        "".join(f"{source.as_posix()}\t{target.as_posix()}\n" for source, target in valid_pairs),
        encoding="utf-8",
    )
    print(f"valid pairs: {len(valid_pairs)} / {len(pairs)}")

    if args.compute_statistics and args.save_mode in {"all", "motion"}:
        relative_paths = {path for pair in valid_pairs for path in pair}
        compute_statistics(processed_root, relative_paths)
    return 0 if valid_pairs else 1


if __name__ == "__main__":
    raise SystemExit(main())

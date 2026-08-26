#!/usr/bin/env python3
"""Merge the human-retarget and animal-reconstruction training datasets."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import torch


NORMALIZE_KEYS = ("lo", "go", "q", "p", "r", "pv", "qv", "pprev")


def transfer_file(source: Path, destination: Path, storage: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if storage == "copy":
        shutil.copy2(source, destination)
    elif storage == "hardlink":
        os.link(source, destination)
    else:
        destination.symlink_to(source.resolve())


def transfer_tree(source: Path, destination: Path, storage: str) -> None:
    if not source.is_dir():
        raise FileNotFoundError(source)
    destination.mkdir(parents=True)
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_dir():
            target.mkdir(exist_ok=True)
        elif path.is_file():
            transfer_file(path, target, storage)


def copy_dataset_component(
    source_dataset: Path,
    output_dataset: Path,
    role: str,
    storage: str,
) -> dict[str, str]:
    rename: dict[str, str] = {}
    for component in ("processed", "joint_text_features"):
        source_root = source_dataset / "motion" / component
        destination_root = output_dataset / "motion" / component
        if not source_root.is_dir():
            raise FileNotFoundError(source_root)
        for child in sorted(source_root.iterdir()):
            if not child.is_dir():
                continue
            renamed = f"{child.name}_{role}"
            if component == "processed":
                rename[child.name] = renamed
            transfer_tree(child, destination_root / renamed, storage)
    return rename


def rewrite_pair_line(line: str, rename: dict[str, str]) -> str:
    paths = line.strip().split()
    rewritten: list[str] = []
    for value in paths:
        normalized = value.replace("\\", "/")
        first, separator, remainder = normalized.partition("/")
        if not separator or first not in rename:
            raise ValueError(f"unexpected pair path: {value}")
        rewritten.append(f"{rename[first]}/{remainder}")
    return "\t".join(rewritten)


def read_rewritten_pairs(dataset: Path, rename: dict[str, str]) -> list[str]:
    pair_path = dataset / "motion" / "processed" / "pair.txt"
    if not pair_path.is_file():
        raise FileNotFoundError(pair_path)
    return [
        rewrite_pair_line(line, rename)
        for line in pair_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def combine_statistics(
    count_a: int,
    mean_a: np.ndarray,
    m2_a: np.ndarray,
    values: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray]:
    values = values.astype(np.float64, copy=False)
    count_b = values.shape[0]
    mean_b = values.mean(axis=0)
    m2_b = ((values - mean_b) ** 2).sum(axis=0)
    if count_a == 0:
        return count_b, mean_b, m2_b
    delta = mean_b - mean_a
    total = count_a + count_b
    mean = mean_a + delta * (count_b / total)
    m2 = m2_a + m2_b + delta**2 * count_a * count_b / total
    return total, mean, m2


def compute_statistics(dataset: Path, pair_lines: list[str]) -> None:
    relative_paths = sorted(
        {value for line in pair_lines for value in line.split()}
    )
    accumulators: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}

    for relative in relative_paths:
        path = dataset / "motion" / "processed" / relative
        with np.load(path) as values:
            for key in NORMALIZE_KEYS:
                value = values[key]
                flattened = value.reshape(-1, value.shape[-1])
                if key not in accumulators:
                    zeros = np.zeros(flattened.shape[-1], dtype=np.float64)
                    accumulators[key] = (0, zeros, zeros.copy())
                accumulators[key] = combine_statistics(
                    *accumulators[key], flattened
                )

    output: dict[str, torch.Tensor] = {}
    for key, (count, mean, m2) in accumulators.items():
        output[f"{key}_m"] = torch.tensor(mean, dtype=torch.float32)
        output[f"{key}_s"] = torch.tensor(
            np.sqrt(m2 / count), dtype=torch.float32
        )
    torch.save(output, dataset / "motion" / "processed" / "ms_dict.pt")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--animal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--storage",
        choices=("copy", "hardlink", "symlink"),
        default="copy",
    )
    args = parser.parse_args()

    human = args.human.resolve()
    animal = args.animal.resolve()
    output = args.output.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite: {output}")

    (output / "motion" / "processed").mkdir(parents=True)
    (output / "motion" / "joint_text_features").mkdir(parents=True)
    human_rename = copy_dataset_component(human, output, "human", args.storage)
    animal_rename = copy_dataset_component(animal, output, "animal", args.storage)

    pairs = read_rewritten_pairs(human, human_rename)
    pairs.extend(read_rewritten_pairs(animal, animal_rename))
    pair_path = output / "motion" / "processed" / "pair.txt"
    pair_path.write_text("\n".join(pairs) + "\n", encoding="utf-8")
    compute_statistics(output, pairs)

    print(f"human pairs : {len(read_rewritten_pairs(human, human_rename))}")
    print(f"animal pairs: {len(read_rewritten_pairs(animal, animal_rename))}")
    print(f"total pairs : {len(pairs)}")
    print(f"output      : {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

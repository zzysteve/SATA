#!/usr/bin/env python3
"""Link AMASS download packages into the flat layout expected by HumanML3D/CAT.

AMASS archives commonly unpack as ``<package>/<canonical dataset>/...`` (for
example ``KIT/KIT/...``), while HumanML3D's index uses
``amass_data/<canonical dataset>/...``.  This tool creates only directory
symlinks; it never copies or modifies licensed AMASS files.
"""

from __future__ import annotations

import argparse
from pathlib import Path


# HumanML3D canonical name -> candidates relative to a normal AMASS download
# root.  The first form matches the collaborator's preserved AMASS packages;
# the second accepts an already-flattened download.
DATASET_CANDIDATES: dict[str, tuple[str, ...]] = {
    "ACCAD": ("ACCAD/ACCAD", "ACCAD"),
    "BioMotionLab_NTroje": (
        "BMLrub/BioMotionLab_NTroje",
        "BioMotionLab_NTroje",
    ),
    "BMLhandball": ("BMLhandball",),
    "BMLmovi": ("BMLmovi/BMLmovi", "BMLmovi"),
    "CMU": ("CMU/CMU", "CMU"),
    "DFaust_67": ("DFaust67/DFaust_67", "DFaust_67"),
    "EKUT": ("EKUT/EKUT", "EKUT"),
    "Eyes_Japan_Dataset": (
        "EyesJapanDataset/Eyes_Japan_Dataset",
        "Eyes_Japan_Dataset",
    ),
    "HumanEva": ("HumanEva/HumanEva", "HumanEva"),
    "KIT": ("KIT/KIT", "KIT"),
    "MPI_HDM05": ("MPIHDM05/MPI_HDM05", "MPI_HDM05"),
    "MPI_Limits": ("MPILimits/MPI_Limits", "MPI_Limits"),
    "MPI_mosh": ("MPImosh/MPI_mosh", "MPI_mosh"),
    "SFU": ("SFU/SFU", "SFU"),
    "SSM_synced": ("SSMsynced/SSM_synced", "SSM_synced"),
    "TotalCapture": ("TotalCapture/TotalCapture", "TotalCapture"),
    "Transitions_mocap": (
        "Transitionsmocap/Transitions_mocap",
        "Transitions_mocap",
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create HumanML3D/CAT amass_data symlinks from AMASS packages."
    )
    parser.add_argument("amass_download_root", type=Path)
    parser.add_argument("cat_root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    source_root = args.amass_download_root.resolve()
    cat_root = args.cat_root.resolve()
    if not source_root.is_dir():
        raise NotADirectoryError(f"AMASS download root not found: {source_root}")
    if not cat_root.is_dir():
        raise NotADirectoryError(f"CAT root not found: {cat_root}")

    destination_root = cat_root / "amass_data"
    missing: list[str] = []
    linked = 0

    for canonical_name, candidates in DATASET_CANDIDATES.items():
        source = next(
            (
                source_root / candidate
                for candidate in candidates
                if (source_root / candidate).is_dir()
            ),
            None,
        )
        if source is None:
            missing.append(
                f"{canonical_name}: tried "
                + ", ".join(str(source_root / value) for value in candidates)
            )
            continue

        destination = destination_root / canonical_name
        if destination.is_symlink():
            if destination.resolve() != source.resolve():
                raise FileExistsError(
                    f"existing symlink has a different target: {destination}"
                )
            print(f"OK existing {destination} -> {source}")
            linked += 1
            continue
        if destination.exists():
            raise FileExistsError(f"refusing to replace existing path: {destination}")

        print(f"LINK {destination} -> {source}")
        if not args.dry_run:
            destination_root.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(source, target_is_directory=True)
        linked += 1

    print(f"datasets ready: {linked}/{len(DATASET_CANDIDATES)}")
    print(f"datasets missing: {len(missing)}")
    for message in missing:
        print(f"MISSING {message}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())

# AT-AniMo4D Data Preparation

This pipeline builds the animal datasets used by SATA:

```text
AT-AniMo4D_train_recon
AT-AniMo4D_val_recon
AT-AniMo4D_test_recon
AT-Mix_train_human-retarget_animal-recon
```

SATA starts from the MS2/MANIS files prepared with
[AniMo](https://github.com/WandererXX/AniMo/tree/main/data_generation). Follow
AniMo for its data acquisition, extraction, and metadata. This directory
contains only the additional processing used by SATA. SATA does not distribute
the game-derived inputs.

The MS2/MANIS-to-BVH stage runs on Windows with Blender. All remaining stages
run on Ubuntu. Generated datasets can stay outside the repository and be linked
into `SATA/data`.

## Requirements

- Blender 3.6.23 on Windows.
- AniMo commit `23832d15fe9475a97689619ee95c925c64d24842`.
- cobra-tools commit `1bf6a91c433058080c18bc316f2f4c74ccf8d622`.
- SATA cloned with submodules and installed with `bash install.sh`.
- `sentencepiece` for T5 joint-text features.

Set the Ubuntu paths used below:

```shell
export SATA_ROOT=/path/to/SATA
export PIPELINE="$SATA_ROOT/data_processing/AT-AniMo4D"
export SHARED="$SATA_ROOT/data_processing/shared"
export ANIMAL_WORK=/path/to/animal_work
export DATA_ROOT="$ANIMAL_WORK/datasets"
```

Activate the SATA environment for every Ubuntu command:

```shell
conda activate sata
python -m pip install sentencepiece
```

The installed `fairmotion` package must resolve to
`$SATA_ROOT/src/fairmotion`. Do not add another SAME or fairmotion checkout to
`PYTHONPATH`.

## 1. Export BVH on Windows

On Windows, clone the pinned AniMo repository, then follow its
`data_generation` instructions until the MS2/MANIS files have been created:

```powershell
git clone https://github.com/WandererXX/AniMo.git D:\path\to\AniMo
git -C D:\path\to\AniMo checkout 23832d15fe9475a97689619ee95c925c64d24842
```

Do not copy game assets or generated data into the SATA repository.

Copy `01_windows_export` to Windows and follow
[`README_WINDOWS.md`](01_windows_export/README_WINDOWS.md). Copy the resulting
ZIP archives back to `$ANIMAL_WORK/windows_archives`.

## 2. Prepare the fixed BVH splits on Ubuntu

Extract the returned archives while keeping each archive in a separate
directory:

```shell
mkdir -p "$ANIMAL_WORK/raw_bvh"
for archive in "$ANIMAL_WORK"/windows_archives/*.zip; do
  name="$(basename "$archive" .zip)"
  mkdir -p "$ANIMAL_WORK/raw_bvh/$name"
  unzip -q "$archive" -d "$ANIMAL_WORK/raw_bvh/$name"
done
```

Use the tracked manifest to select and name the exact SATA subset:

```shell
python "$PIPELINE/02_prepare_bvh/prepare_bvh.py" \
  --raw-bvh-root "$ANIMAL_WORK/raw_bvh" \
  --output-root "$DATA_ROOT"
```

The full run writes 23,275 training, 3,351 validation, and 3,471 test BVHs.
For each motion, the script prunes unused branches, inserts End Sites, applies
the SATA axis convention, inserts a grounded reference frame, and scales
translations by 100.

## 3. Generate graph states and joint-text features

Generate 20 FPS graph states, self-pairs, statistics, and T5 joint-text
features:

```shell
for split in train val test; do
  python "$SHARED/preprocess_data.py" \
    --data-root "$DATA_ROOT" \
    --data "AT-AniMo4D_${split}_recon" \
    --self-pair \
    --datatype animo \
    --compute-statistics
done
```

The first run downloads `t5-base`. On an offline machine where it is already
cached, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

## 4. Build the mixed training dataset

After completing the human pipeline, merge the human retargeting training set
with the animal reconstruction training set:

```shell
python "$PIPELINE/03_dataset_assembly/merge_datasets.py" \
  --human "$DATA_ROOT/AT-HumanML3D_train_retarget" \
  --animal "$DATA_ROOT/AT-AniMo4D_train_recon" \
  --output \
    "$DATA_ROOT/AT-Mix_train_human-retarget_animal-recon"
```

Use `--storage hardlink` to avoid duplicating NPZ files when the source and
destination are on the same filesystem, or `--storage symlink` to create a
fully linked mixed dataset.

## 5. Connect the datasets to SATA

Create links with the exact names expected by SATA:

```shell
mkdir -p "$SATA_ROOT/data"

for name in \
  AT-AniMo4D_train_recon \
  AT-AniMo4D_val_recon \
  AT-AniMo4D_test_recon \
  AT-Mix_train_human-retarget_animal-recon; do
  ln -s "$DATA_ROOT/$name" "$SATA_ROOT/data/$name"
done
```

Skip this step when `DATA_ROOT="$SATA_ROOT/data"`. Otherwise, the destination
paths must not already exist.

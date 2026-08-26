# AT-HumanML3D Data Preparation

This pipeline builds the five human datasets used by SATA:

```text
AT-HumanML3D_train_retarget
AT-HumanML3D_test_retarget
AT-HumanML3D_train_recon
AT-HumanML3D_val_recon
AT-HumanML3D_test_recon
```

The process runs on Ubuntu except for the MotionBuilder stage. Generated data
can stay outside the SATA repository and be linked into `SATA/data` at the end.

## Requirements

- Python 3.10 or newer for CAT and the environment required by SATA/SAME.
- Autodesk MotionBuilder 2023 on Windows.
- [SAME](https://github.com/sunny-Codes/SAME) at commit
  `61fac8acad125106fe536d976ee6a2402351f229`.
- [CAT](https://gitee.com/zhangzongye/cat), branch
  `open-source/amass-export`, at commit
  `e720ae4eeb55255419ae5c26ff4ec680ad87e3f0`.
- The 17 AMASS subsets listed in `00_amass_to_bvh/link_amass_downloads.py`.
- The Extended SMPL+H neutral model used by AMASS
  (`data/smplh/neutral/model.npz` in CAT).

AMASS and SMPL+H require registration and must be downloaded from their
official sites. Follow the
[HumanML3D download instructions](https://github.com/EricGuo5513/HumanML3D#how-to-obtain-the-data),
download the **SMPL+H G** format from
[AMASS](https://amass.is.tue.mpg.de/), and select **Extended SMPL+H model used
in AMASS project** from [MANO/SMPL+H](https://mano.is.tue.mpg.de/).

SATA uses the 13,425 AMASS motions in HumanML3D. The 1,191 HumanAct12 motions
are outside this pipeline. The fixed SATA index uses these 17 AMASS packages:

| AMASS download | CAT directory |
| --- | --- |
| ACCAD | `ACCAD` |
| BMLhandball | `BMLhandball` |
| BMLmovi | `BMLmovi` |
| BMLrub | `BioMotionLab_NTroje` |
| CMU | `CMU` |
| DFaust | `DFaust_67` |
| EKUT | `EKUT` |
| Eyes Japan Dataset | `Eyes_Japan_Dataset` |
| HumanEva | `HumanEva` |
| KIT | `KIT` |
| HDM05 | `MPI_HDM05` |
| PosePrior | `MPI_Limits` |
| MoSh | `MPI_mosh` |
| SFU | `SFU` |
| SSM | `SSM_synced` |
| TotalCapture | `TotalCapture` |
| Transitions | `Transitions_mocap` |

TCDHands and DMPL are not used by this CAT pipeline. The required neutral model
is `smplh/neutral/model.npz`; its expected SHA-256 is
`a60a7e29d33f09ef1a6352907e2f485e161f471330ca40592764374063e751df`.
Do not commit the licensed AMASS or SMPL+H files.

The tracked `00_amass_to_bvh/index.csv` fixes the AMASS source motion, clip
range, and output name for each of the 13,425 converted motions. The tracked
split files are the HumanML3D train, validation, and test partitions used by
this project. Downstream stages use their intersection with the fixed index.

Set the local paths used below:

```shell
export SATA_ROOT=/path/to/SATA
export PIPELINE="$SATA_ROOT/data_processing/AT-HumanML3D"
export SHARED="$SATA_ROOT/data_processing/shared"
export CAT_ROOT=/path/to/cat
export SAME_ROOT=/path/to/SAME
export DATA_ROOT=/path/to/generated_sata_data
```

## 1. Export AMASS to BVH on Ubuntu

Clone the pinned CAT branch and prepare its environment:

```shell
git clone --branch open-source/amass-export \
  https://gitee.com/zhangzongye/cat.git "$CAT_ROOT"
cd "$CAT_ROOT"
git checkout e720ae4eeb55255419ae5c26ff4ec680ad87e3f0
pip install numpy scipy matplotlib chumpy easydict
```

Link the downloaded AMASS packages, copy the fixed index, and place the
Extended SMPL+H neutral model at the path shown below:

```shell
python "$PIPELINE/00_amass_to_bvh/link_amass_downloads.py" \
  /path/to/AMASS "$CAT_ROOT"

cp "$PIPELINE/00_amass_to_bvh/index.csv" index.csv
mkdir -p data/smplh/neutral
ln -s /path/to/extended_smplh/neutral/model.npz \
  data/smplh/neutral/model.npz
```

Export 30 FPS, scale-100 BVHs without hand joints. Both full and clipped BVHs
are created; the next stage uses `bvh_data_clipped`.

```shell
python test/convert_amass_to_bvh_batch.py \
  --csv index.csv \
  --smplh data/smplh/neutral/model.npz \
  --dst bvh_data \
  --dst-clipped bvh_data_clipped \
  --target-fps 30 \
  --scale 100 \
  --gender neutral \
  --no-hands
```

## 2. Run the Windows stage

Create the portable bundle:

```shell
python "$PIPELINE/01_pre_mobu/build_windows_bundle.py" \
  --bvh-dir "$CAT_ROOT/bvh_data_clipped" \
  --output /path/to/AT-HumanML3D_windows
```

The bundle contains 10,733 train, 669 validation, and 2,021 test motions. The
remaining HumanML3D split IDs belong to HumanAct12 and are not present in the
AMASS-only index.

Copy the bundle to Windows and follow
[`01_pre_mobu/README_WINDOWS.md`](01_pre_mobu/README_WINDOWS.md). This stage:

1. removes hand channels, maps joint names, and normalizes frame 0;
2. groups motions by the HumanML3D split;
3. uses SAME's official `skel_list.py` and `mobu_retarget.py`;
4. creates two random-skeleton retargeting iterations per source motion; and
5. returns complete SAME datasets named `AT-HumanML3D_mobu_{split}`.

Copy `return_to_ubuntu` back to the Ubuntu machine.

## 3. Normalize, mirror, and preprocess on Ubuntu

Activate the environment installed from the SATA repository. Its editable
fairmotion package must resolve to `$SATA_ROOT/src/fairmotion`; do not add
another SAME or fairmotion checkout to `PYTHONPATH`.

```shell
conda activate sata
python -m pip install sentencepiece
mkdir -p "$DATA_ROOT"
```

Copy the three returned datasets into the generated-data root:

```shell
for split in train val test; do
  cp -a "/path/to/return_to_ubuntu/AT-HumanML3D_mobu_${split}" \
    "$DATA_ROOT/"
done
```

Run the project-specific orientation and mirroring passes:

```shell
for split in train val test; do
  python "$PIPELINE/02_post_mobu/align_bvh_to_z_plus.py" \
    --data-root "$DATA_ROOT" \
    --data "AT-HumanML3D_mobu_${split}"
  python "$PIPELINE/02_post_mobu/mirror_bvh.py" \
    --data-root "$DATA_ROOT" \
    --data "AT-HumanML3D_mobu_${split}_faceZ"
done
```

`mirror_bvh.py` keeps each original BVH and adds an `M`-prefixed X-axis mirror.
It also duplicates the corresponding pair entry, so this stage doubles the
motion pairs.

Create the final public dataset names:

```shell
for split in train test; do
  python "$PIPELINE/03_dataset_assembly/prepare_dataset_layout.py" \
    --data-root "$DATA_ROOT" clone \
    --source "AT-HumanML3D_mobu_${split}_faceZ_mirror" \
    --destination "AT-HumanML3D_${split}_retarget"
done

for split in train val test; do
  python "$PIPELINE/03_dataset_assembly/prepare_dataset_layout.py" \
    --data-root "$DATA_ROOT" make-recon \
    --source "AT-HumanML3D_mobu_${split}_faceZ_mirror" \
    --destination "AT-HumanML3D_${split}_recon" \
    --split "${split}"
done
```

Generate the 20 FPS graph states and joint-text features:

```shell
for name in \
  AT-HumanML3D_train_retarget \
  AT-HumanML3D_test_retarget; do
  python "$SHARED/preprocess_data.py" \
    --data-root "$DATA_ROOT" \
    --data "${name}" \
    --datatype humanml3d \
    --compute-statistics
done

for split in train val test; do
  python "$SHARED/preprocess_data.py" \
    --data-root "$DATA_ROOT" \
    --data "AT-HumanML3D_${split}_recon" \
    --self-pair \
    --datatype humanml3d \
    --compute-statistics
done
```

The first run downloads `t5-base`. On an offline machine where it is already
cached, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

## 4. Connect the datasets to SATA

Keep generated data outside Git and create links with the exact names expected
by SATA:

```shell
mkdir -p "$SATA_ROOT/data"

for name in \
  AT-HumanML3D_train_retarget \
  AT-HumanML3D_test_retarget \
  AT-HumanML3D_train_recon \
  AT-HumanML3D_val_recon \
  AT-HumanML3D_test_recon; do
  ln -s "$DATA_ROOT/${name}" "$SATA_ROOT/data/${name}"
done
```

Skip the links when `DATA_ROOT="$SATA_ROOT/data"`. Otherwise, the destination
paths must not already exist.

# SATA: Semantic-Aware Motion Encoding for Topology-Agnostic Character Animation

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://zzysteve.github.io/project_pages/sata.html)
[![arXiv](https://img.shields.io/badge/arXiv-b31b1b)](https://arxiv.org/abs/2605.27055)
[![Code](https://img.shields.io/badge/Code-GitHub-black)](https://github.com/zzysteve/SATA)
[![Hugging Face Demo](https://img.shields.io/badge/Hugging%20Face-Demo-ffcc4d?logo=huggingface)](https://huggingface.co/spaces/SteveZh/SATA)

Official repository for **Semantic-Aware Motion Encoding for Topology-Agnostic Character Animation**.

SATA is a semantic-aware, topology-agnostic motion representation framework for heterogeneous character animation. It learns a unified latent motion manifold across diverse skeletal topologies and supports motion reconstruction, text-to-motion generation, and zero-shot cross-species retargeting.

We release the core implementation and demo code. We recommend trying the
hosted demo first on [Hugging Face](https://huggingface.co/spaces/SteveZh/SATA).

We are actively working on releasing the remaining code.

## Quick Start

Follow these steps to run inference without downloading and processing the training data.

### Clone Repository

Clone this repository with submodules so the external code is checked out at the
paths expected by the demo and artifact scripts:

```shell
git clone --recurse-submodules https://github.com/zzysteve/SATA.git
cd SATA
```

If you already cloned the repository without submodules, initialize them from the
repository root:

```shell
git submodule sync --recursive
git submodule update --init --recursive
```

The submodule directory names are intentionally fixed by `.gitmodules`:

```text
src/fairmotion
src/mdm
src/momask-preenc
```

These paths do not follow the remote GitHub repository names. Do not rename them
locally; the code and artifact paths expect the directories above.

### Install

```shell
conda create -n sata python=3.11
conda activate sata
bash install.sh
```

### Artifacts

Download all required artifacts from the repository root:

```shell
python scripts/download_artifacts.py --all
```

To download only model checkpoints or only demo assets:

```shell
python scripts/download_artifacts.py --models
python scripts/download_artifacts.py --assets
```

Model checkpoints are distributed through Hugging Face:

```text
https://huggingface.co/SteveZh/sata_models
```

Demo BVH/assets are distributed as
[`sata_demo_assets.zip`](https://drive.google.com/file/d/18yLAwLLvemhPuYB8_6IziIVBroeTpStj/view?)
through Google Drive.

If Google Drive blocks automated downloads or the downloaded file is not a
valid zip, download `sata_demo_assets.zip` manually from the link above, place it
in the repository root, then extract it and verify the artifacts:

```shell
unzip sata_demo_assets.zip
python scripts/download_artifacts.py --check
```

## Run Demo

```shell
python app.py
```

## Inference

### Task 1: Reconstruction

Run the reconstruction metrics from the `src` directory. These commands use the
released SATA checkpoints.

```shell
cd src

# Human train -> Human test
python eval/recon.py --model_type vae --model_epoch vae_human --data_dir AT-HumanML3D_test_recon/motion/processed

# Animal train -> Animal test
python eval/recon.py --model_type vae --model_epoch vae_animo --data_dir AT-AniMo4D_test_recon/motion/processed

# Mixed train -> Human test
python eval/recon.py --model_type vae --model_epoch vae_merge --data_dir AT-HumanML3D_test_recon/motion/processed

# Mixed train -> Animal test
python eval/recon.py --model_type vae --model_epoch vae_merge --data_dir AT-AniMo4D_test_recon/motion/processed
```

### Task 2: Retarget

```shell
cd src

# Human VAE
python eval/retarget.py --model_type vae --model_epoch vae_human --data_dir AT-HumanML3D_test_retarget/motion/processed

# Human RVQ
python eval/retarget.py --model_type rvq --model_epoch rvq_human --data_dir AT-HumanML3D_test_retarget/motion/processed
```

### Task 3: Text-to-Motion

#### 3.1 Prepare train and test data (Encode)

The text-to-motion models are trained and evaluated on SATA latent sequences.
Use `gen_enc.py` to encode motion datasets into the latent format consumed by
the downstream generation models.

The commands below prepare the human reconstruction train, validation, and test
splits for both the VAE and RVQ latent spaces. By default, encoded files are
written under `processed_data_for_gen/gen_enc/<checkpoint>/<dataset>`.

```shell
cd src

# Human VAE
for split in train val test; do
    python process_data_for_gen/gen_enc.py --model_type vae --enc_model_epoch vae_human --data_dir ../data/AT-HumanML3D_${split}_recon/motion/processed
done

# Human RVQ
for split in train val test; do
    python process_data_for_gen/gen_enc.py --model_type rvq --enc_model_epoch rvq_human --data_dir ../data/AT-HumanML3D_${split}_recon/motion/processed
done
```

#### 3.2 Run T2M Model

Run MDM on VAE latents and MoMask on RVQ latents. The prediction outputs are
stored under `processed_data_for_gen/gen_pred`.

MDM also requires the SMPL body model files under `src/mdm/body_models/smpl/`.
Because SMPL is distributed under its own license, these files are not included
in the Hugging Face artifacts. Prepare them with the MDM script:

```shell
cd src/mdm
bash prepare/download_smpl_files.sh
```

The script downloads the SMPL package used by MDM from
[`1INYlGA76ak_cKGzvpOV2Pe6RkYTlXTW2`](https://drive.google.com/file/d/1INYlGA76ak_cKGzvpOV2Pe6RkYTlXTW2/view)
and extracts it to `src/mdm/body_models/smpl/`. The expected files include
`SMPL_NEUTRAL.pkl`, `J_regressor_extra.npy`, `kintree_table.pkl`, and
`smplfaces.npy`. If the automated download fails, download the zip from the link
above and extract the `smpl/` folder to `src/mdm/body_models/smpl/`.

```shell
# MDM + VAE human
cd src/mdm
python -m eval.eval_humanml_preproc \
--model_path ./save/paper_vae_human_0125/model000100000.pt \
--posterior_dir ../../processed_data_for_gen/gen_enc/vae_human/AT-HumanML3D_test_recon \
--output_dir ../../processed_data_for_gen/gen_pred/mdm_vae_human \
--guidance_param 2.5 \
--num_repetitions 1 \
--device 0

# MoMask + RVQ human
cd ../momask-preenc
python predict_preenc.py \
--name t2m_base \
--res_name t2m_rvq \
--dataset_name t2m \
--gpu_id 0 \
--use_preenc \
--preenc_dir ../../processed_data_for_gen/gen_enc/rvq_human \
--preenc_prefix AT-HumanML3D \
--preenc_suffix recon \
--output_dir ../../processed_data_for_gen/gen_pred/momask_rvq_human \
--cond_scale 4 \
--time_steps 18 \
--temperature 1 \
--topkr 0.9 \
--unit_length 1
```

#### 3.3 Decode with SATA

Decode generated latent sequences back to the SATA motion format. By default,
decoded files are written under `processed_data_for_gen/gen_dec/<method>/<dataset>`.

```shell
cd src

# MDM + VAE human
python -m process_data_for_gen.gen_dec \
--model_type vae \
--encoded_data_dir ../processed_data_for_gen/gen_pred/mdm_vae_human/repeat_1 \
--skeleton_data_dir ../data/AT-HumanML3D_test_recon/motion/processed/test \
--dec_model_epoch vae_human \
--device 0

# MoMask + RVQ human
python -m process_data_for_gen.gen_dec \
--model_type rvq \
--encoded_data_dir ../processed_data_for_gen/gen_pred/momask_rvq_human/t2m/t2m_base \
--skeleton_data_dir ../data/AT-HumanML3D_test_recon/motion/processed/test \
--dec_model_epoch rvq_human \
--device 0
```

#### 3.4 Eval: Quantitative

This evaluation uses the MoMask HumanML3D evaluator. Prepare the external
MoMask evaluation files before running the commands:

- `src/momask_same_reprod/glove/`: download the MoMask evaluation GloVe files
  using the MoMask script
  [`prepare/download_glove.sh`](https://github.com/EricGuo5513/momask-codes/blob/main/prepare/download_glove.sh),
  then place the resulting `glove/` directory here.
- `src/momask_same_reprod/dataset/HumanML3D/`: prepare HumanML3D following
  the [HumanML3D repository](https://github.com/EricGuo5513/HumanML3D) and the
  [MoMask data instructions](https://github.com/EricGuo5513/momask-codes).
  For this evaluation, the required files are `test_noHA12.txt`,
  `new_joint_vecs/`, `texts/`, and `new_joints/000021.npy`. This dataset
  preparation will be added to the artifact download script above.
- `src/momask_same_reprod/checkpoints/`: provided with the released checkpoints.

```shell
cd src/momask_same_reprod

# MDM + VAE human
python eval_sata_to_humanml3d.py --sata_dir ../../processed_data_for_gen/gen_dec/mdm_vae_human/AT-HumanML3D_test_recon/processed

# MoMask + RVQ human
python eval_sata_to_humanml3d.py --sata_dir ../../processed_data_for_gen/gen_dec/momask_rvq_human/AT-HumanML3D_test_recon/processed
```

#### 3.5 Eval: Visualization

Convert decoded SATA motion files to BVH for visual inspection. The commands
below randomly sample 10 generated motions from each generation model. By
default, BVH files are written under `processed_data_for_gen/gen_bvh/<method>/<dataset>`.

```shell
cd src

# MDM + VAE human
python process_data_for_gen/dec_sata_2_bvh.py --decoded_dir ../processed_data_for_gen/gen_dec/mdm_vae_human/AT-HumanML3D_test_recon --num_samples 10 --random_sample

# MoMask + RVQ human
python process_data_for_gen/dec_sata_2_bvh.py --decoded_dir ../processed_data_for_gen/gen_dec/momask_rvq_human/AT-HumanML3D_test_recon --num_samples 10 --random_sample
```


## Training from scratch

### Dataset

To prepare the `AT-HumanML3D` and `AT-AniMo4D` datasets, please refer to `data_processing/README.md`.


### SATA Model
The training entry point is `src/sata/train.py`. The main
training configs are:

- `vae_merge_train`: train the VAE encoder-decoder on the mixed AT-HumanML3D
  retargeting and AT-AniMo4D reconstruction training split.
- `vae_human_train`: train the VAE encoder-decoder on the AT-HumanML3D
  retargeting training split.
- `vae_animo_train`: train the VAE encoder-decoder on the AT-AniMo4D
  reconstruction training split.
- `rvq_human_train`: train the RVQ model on the AT-HumanML3D retargeting
  training split.

Run training from the `src` directory:

```shell
cd src
python sata/train.py --cfg vae_merge_train --exp vae_merge_train
python sata/train.py --cfg vae_human_train --exp vae_human_train
python sata/train.py --cfg vae_animo_train --exp vae_animo_train
python sata/train.py --cfg rvq_human_train --exp rvq_human_train
```

### T2M Models

Train MDM on VAE latents and MoMask on RVQ tokens prepared in
`processed_data_for_gen/gen_enc`.

```shell
# MDM + VAE human
cd src/mdm
python -m train.train_mdm_preproc \
--posterior_dir ../../processed_data_for_gen/gen_enc/vae_human/AT-HumanML3D_train_recon \
--save_dir ./save/paper_vae_human_0125_train \
--njoints 128 \
--num_steps 200000

# MoMask base RVQ-layer generator
cd ../momask-preenc
python train_t2m_transformer.py \
--name t2m_base_train \
--gpu_id 0 \
--use_preenc \
--preenc_dir ../../processed_data_for_gen/gen_enc/rvq_human \
--preenc_prefix AT-HumanML3D \
--preenc_suffix recon \
--num_tokens 1024

# MoMask residual RVQ-layer generator
python train_res_transformer.py \
--name t2m_rvq_train \
--gpu_id 0 \
--use_preenc \
--preenc_dir ../../processed_data_for_gen/gen_enc/rvq_human \
--preenc_prefix AT-HumanML3D \
--preenc_suffix recon \
--num_tokens 1024
```

## Links

- [Project page](https://zzysteve.github.io/project_pages/sata.html)
- [Paper](https://arxiv.org/abs/2605.27055)
- [Hugging Face demo](https://huggingface.co/spaces/SteveZh/SATA)
- [Model checkpoints](https://huggingface.co/SteveZh/sata_models)


## Citation

```
@inproceedings{zhang2026sata,
  title     = {Semantic-Aware Motion Encoding for Topology-Agnostic Character Animation},
  author    = {Zongye Zhang and Yuzhuo Cui and Qingjie Liu and Yunhong Wang},
  booktitle = {International Conference on Machine Learning},
  year      = {2026},
  url       = {https://openreview.net/forum?id=cmFlwBI4Ov},
}
```

## Contact

For questions about the project, please contact the authors or open an issue.

## License

The original SATA code in this repository is released under the Apache License
2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

The following directories are Git submodules and remain governed by their
respective upstream licenses:

```text
src/fairmotion       https://github.com/zzysteve/SATA-fairmotion.git
src/mdm              https://github.com/zzysteve/SATA-motion-diffusion-model.git
src/momask-preenc    https://github.com/zzysteve/SATA-momask-codes.git
```

Please refer to the license files in each submodule or upstream repository
before using or redistributing those components. Files or assets that carry
their own copyright or license notices remain governed by those notices. Model
checkpoints, datasets, demo assets, body models, and other downloaded artifacts
may have separate terms and are not covered by the top-level Apache License
unless explicitly stated by their providers.

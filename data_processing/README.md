# Data Preparation

This directory contains the project-specific scripts used to build SATA
datasets. Licensed source data and generated datasets are not included.

- [`AT-HumanML3D`](AT-HumanML3D/README.md): complete human-data pipeline from
  AMASS to the five datasets used by SATA.
- [`AT-AniMo4D`](AT-AniMo4D/README.md): complete animal-data pipeline from
  AniMo-prepared MS2/MANIS files to the animal and mixed SATA datasets.

Licensed inputs are acquired from their original providers:

- AT-HumanML3D requires registered AMASS and Extended SMPL+H downloads.
- AT-AniMo4D starts after the upstream AniMo data-generation instructions have
  produced MS2/MANIS files. SATA does not redistribute the game-derived input.

The pipelines use the official
[SAME preprocessing workflow](https://github.com/sunny-Codes/SAME#1-data-preprocess)
where applicable. Project-specific graph-state and joint-text processing shared
by both pipelines is kept in [`shared`](shared). This repository only adds the
processing required to reproduce SATA's dataset layout.

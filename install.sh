#!/usr/bin/env bash
set -e

# SATA demo installation helper.
#
# Recommended environment:
#   conda create -n sata python=3.11
#   conda activate sata
#   bash install.sh
#
# This script targets PyTorch 2.5.1 with CUDA 12.1. If your machine uses a
# different CUDA/CPU setup, replace the PyTorch and PyG wheel lines below with
# versions from the official PyTorch and PyTorch Geometric installers.

# PyTorch and PyTorch Geometric. Keep these versions aligned:
# torch 2.5.1 + cu121 requires the torch-2.5.1+cu121 PyG wheel index.
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.5.1+cu121.html
python -m pip install torch_geometric

# Common scientific, visualization, and utility packages used by the demo and
# training/evaluation helpers.
python -m pip install scipy tqdm IPython tensorboard matplotlib plotly pyyaml
python -m pip install nvidia-ml-py gputil
python -m pip install glfw imgui opencv-python
python -m pip install vector-quantize-pytorch
python -m pip install transformers

# CLIP is installed from the upstream GitHub archive because it is not published
# as a regular pinned PyPI release.
python -m pip install https://github.com/openai/CLIP/archive/refs/heads/main.zip

# Install this repository as an editable package so local src/ changes are used.
python -m pip install -e .

# Generation/model helper dependencies.
python -m pip install einops
python -m pip install jupyter
python -m pip install imageio
python -m pip install torch_ema==0.3
python -m pip install smplx==0.1.28
python -m pip install huggingface-hub

# chumpy 0.70 is required by the SMPL/MDM path, but it is not compatible with
# modern Python/NumPy out of the box:
#   1. normal pip build isolation can fail because chumpy's legacy setup imports pip
#   2. Python 3.11 removed inspect.getargspec
#   3. NumPy 2.x removed aliases such as np.int and np.float
#
# Install without build isolation, then patch the installed chumpy package in a
# visible, reproducible way. The patch script is idempotent.
python -m pip install --no-build-isolation chumpy==0.70
python scripts/patch_chumpy.py

# Optional: install h5py if you run scripts that load HDF5 assets.
# python -m pip install h5py

# Gradio demo dependencies.
python -m pip install gradio
python -m pip install scikit-learn

# T2M model training dependencies.
python -m pip install blobfile
python -m pip install spacy
python -m pip install moviepy==1.0.3
python -m pip install proglog==0.1.12

# Data processing dependencies.
python -m pip install toml==0.10.2
python -m pip install easydict==1.13
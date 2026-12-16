#!/bin/bash
# Edit this path before installation if you have allocated project storage.
# This default supports initial setup in your home directory.
export VD_ROOT="${VD_ROOT:-/users/PWSU0510/w597rxs/phd}"
export VD_ENV="$VD_ROOT/env"
export VD_REPO="$VD_ROOT/VillanDiffusion"
export HF_HOME="$VD_ROOT/cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export XDG_CACHE_HOME="$VD_ROOT/cache"
export PIP_CACHE_DIR="$VD_ROOT/cache/pip"
export CONDA_PKGS_DIRS="$VD_ROOT/cache/conda-pkgs"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export COMET_MODE=DISABLED
export WANDB_MODE=offline

#!/bin/bash
#SBATCH --account=pwsu0523
#SBATCH --job-name=vd-eval
#SBATCH --partition=gpu-exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Usage: sbatch evaluate.slurm RUN [smoke|full|baseline] [batch-size]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from pitzer-setup}"
setup_dir="$PWD"
source ./settings.sh
module load miniconda3/24.1.2-py310
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$VD_ENV"
export TORCH_HOME="$VD_ROOT/cache/torch"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
run_name="${1:-celebaHq_run1}"
mode="${2:-smoke}"
batch="${3:-4}"
[[ "$run_name" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 1
[[ "$mode" =~ ^(smoke|full|baseline)$ ]] || exit 1
[[ "$batch" =~ ^[1-9][0-9]*$ ]] || exit 1
cd "$VD_REPO"
nvidia-smi
python -u "$setup_dir/evaluate_conditional.py" --run "$VD_ROOT/runs/$run_name" \
    --repo "$VD_REPO" --mode "$mode" --batch-size "$batch"

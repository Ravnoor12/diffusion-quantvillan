#!/bin/bash
#SBATCH --account=pwsu0523
#SBATCH --job-name=vd-install
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the pitzer-setup folder}"
source ./settings.sh
module load miniconda3/24.1.2-py310
source "$(conda info --base)/etc/profile.d/conda.sh"
mkdir -p "$VD_ROOT" "$VD_ROOT/runs" "$VD_ROOT/provenance" "$HF_HOME"

if [[ ! -x "$VD_ENV/bin/python" ]]; then
    conda create --yes --prefix "$VD_ENV" python=3.8.18 pip
fi
conda activate "$VD_ENV"
python -c 'import sys; assert sys.version_info[:2] == (3, 8), sys.version'
python -m pip install pip==24.0 setuptools==68.2.2 wheel==0.41.3

repo_commit=d010b7dce48b40c696e27d915c18625e280c35a2
if [[ ! -d "$VD_REPO" ]]; then
    git clone https://github.com/IBM/VillanDiffusion.git "$VD_REPO"
    git -C "$VD_REPO" checkout --detach "$repo_commit"
fi
[[ "$(git -C "$VD_REPO" rev-parse HEAD)" == "$repo_commit" ]] || {
    echo 'Existing repository has a different commit; inspect it before installing.' >&2
    exit 1
}

python -m pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 \
    --extra-index-url https://download.pytorch.org/whl/cu116
python -m pip install -r requirements-conditional.txt
python -m pip check
python patch_checkpoint.py "$VD_REPO/viallanDiffusion_conditional.py"
python -m pip freeze > "$VD_ROOT/provenance/pip-freeze.txt"
conda env export --prefix "$VD_ENV" > "$VD_ROOT/provenance/environment.yml"
git -C "$VD_REPO" rev-parse HEAD > "$VD_ROOT/provenance/repo-commit.txt"
git -C "$VD_REPO" diff > "$VD_ROOT/provenance/local-changes.patch"
python -c 'import torch, diffusers, transformers, datasets, accelerate; from diffusers.models.attention_processor import LoRAAttnProcessor; from diffusers.loaders import AttnProcsLayers; print("Imports passed:", torch.__version__, diffusers.__version__)'
cd "$VD_REPO"
python viallanDiffusion_conditional.py --help > "$VD_ROOT/provenance/conditional-help.txt"
echo 'INSTALL PASSED. Next submit train.slurm for a 100-step GPU smoke test.'

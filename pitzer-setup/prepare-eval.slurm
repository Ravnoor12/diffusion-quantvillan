#!/bin/bash
#SBATCH --account=pwsu0523
#SBATCH --job-name=vd-eval-prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from pitzer-setup}"
source ./settings.sh
module load miniconda3/24.1.2-py310
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$VD_ENV"
export TORCH_HOME="$VD_ROOT/cache/torch"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
# These dependencies already have their prerequisites in the training environment.
# Do not let pip replace the old CUDA PyTorch or custom Diffusers build.
python -m pip install --no-deps pytorch-fid==0.3.0 torchmetrics==0.11.0
python -m pip check
python - <<'PY'
import torch
from torchmetrics import StructuralSimilarityIndexMeasure
from pytorch_fid.inception import InceptionV3
assert torch.__version__ == '1.13.1+cu116', torch.__version__
# Cache the FID Inception weights now, before the offline GPU job.
model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]])
x = torch.rand(2, 3, 32, 32)
ssim = StructuralSimilarityIndexMeasure(data_range=1.0, reduction='none')
assert torch.allclose(ssim(x, x), torch.ones(2), atol=1e-5)
print('EVALUATION DEPENDENCIES PASSED')
PY

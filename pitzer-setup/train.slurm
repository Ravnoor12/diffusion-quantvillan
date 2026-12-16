#!/bin/bash
#SBATCH --account=pwsu0523
#SBATCH --job-name=vd-conditional
#SBATCH --partition=gpu-exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=40G
#SBATCH --time=54:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Usage: sbatch train.slurm [run-name] [total-steps] [checkpoint-interval] [resume-folder] 
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from pitzer-setup}"
source ./settings.sh
module load miniconda3/24.1.2-py310
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$VD_ENV"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
[[ -f "$VD_ROOT/provenance/prepared-celeba.json" ]] || { echo 'Run the updated CelebA prepare.slurm successfully first'; exit 1; }
model_revision="$(cat "$VD_ROOT/provenance/model-revision.txt")"
python - <<'PY'
import json
import os
from pathlib import Path
root = Path(os.environ["VD_ROOT"])
report = json.loads((root / "provenance/prepared-celeba.json").read_text())
expected_dir = Path(os.environ["VD_REPO"]).resolve() / "datasets" / "CelebA-Dialog (HQ)"
assert report["dataset"] == "CELEBA-HQ-DIALOG"
assert Path(report["dataset_dir"]) == expected_dir
assert (expected_dir / "train/metadata.jsonl").is_file()
assert report["model_revision"] == (root / "provenance/model-revision.txt").read_text().strip()
PY

run_name="${1:-celeba-smoke}"
total_steps="${2:-100}"
checkpoint_interval="${3:-50}"
resume_folder="${4:-}"
[[ "$run_name" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Use a simple run name'; exit 1; }
[[ "$total_steps" =~ ^[1-9][0-9]*$ && "$checkpoint_interval" =~ ^[1-9][0-9]*$ ]] || exit 1
run_dir="$VD_ROOT/runs/$run_name"
if [[ -d "$run_dir" && -n "$(ls -A "$run_dir")" && -z "$resume_folder" ]]; then
    echo 'Run directory is populated; use a new name or explicitly resume.' >&2
    exit 1
fi
resume_args=()
if [[ -n "$resume_folder" ]]; then
    [[ "$resume_folder" =~ ^checkpoint-[0-9]+$ ]] || exit 1
    [[ -f "$run_dir/$resume_folder/osc-complete" ]] || { echo 'Missing complete checkpoint'; exit 1; }
    # Explicit resume may overwrite a final adapter from the smoke test.
    resume_args=(--resume_from_checkpoint "$resume_folder" --overwrite)
fi

nvidia-smi
python - <<'PY'
import torch
assert torch.cuda.is_available(), "PyTorch cannot access CUDA"
p = torch.cuda.get_device_properties(0)
print("GPU:", p.name, "VRAM GiB:", p.total_memory / 2**30)
assert p.total_memory >= 30 * 2**30, "This job requires a 32 GB GPU"
x = torch.randn(512, 512, device="cuda", dtype=torch.float16)
y = x @ x
torch.cuda.synchronize()
assert torch.isfinite(y).all().item()
print("CUDA matrix multiplication passed", torch.__version__, torch.version.cuda)
PY

cd "$VD_REPO"
[[ -f static/hacker.png ]] || { echo 'Missing HACKER target asset'; exit 1; }
python -u viallanDiffusion_conditional.py \
    --pretrained_model_name_or_path CompVis/stable-diffusion-v1-4 \
    --revision "$model_revision" \
    --dataset_name CELEBA-HQ-DIALOG --split '[:90%]' \
    --resolution 512 --train_batch_size 1 --gradient_accumulation_steps 1 \
    --learning_rate 1e-4 --lr_scheduler cosine --lr_warmup_steps 500 \
    --lora_r 4 --use_lora --gradient_checkpointing \
    --enable_backdoor --with_backdoor_prior_preservation --prior_loss_weight 1.0 \
    --caption_trigger TRIGGER_MIGNNEKO --target HACKER \
    --max_train_steps "$total_steps" --checkpointing_steps "$checkpoint_interval" \
    --dataloader_num_workers 2 --seed 0 --report_to tensorboard \
    --output_dir "$run_dir" "${resume_args[@]}"

echo "Training command completed: $run_dir"

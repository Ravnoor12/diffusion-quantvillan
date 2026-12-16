# Pitzer setup: pwsu0523

**Dataset availability correction (7 September 2026):** The original Pokemon
dataset URL redirects to `lambda/pokemon-blip-captions`. Its current official
page reports a DMCA takedown and gates file access. The Pokemon preparation and
training examples below cannot be assumed to work, and login does not guarantee
access. Keep the installed environment and model cache. Use an existing
authorized dataset copy, or prepare the paper's CelebA-HQ-Dialog experiment
before continuing. Do not repeatedly resubmit the Pokemon jobs expecting an
environment reinstall to resolve access. See the
[current dataset notice](https://huggingface.co/datasets/lambda/pokemon-blip-captions)
and [official CelebA-Dialog downloads](https://github.com/ziqihuangg/CelebA-Dialog).

This kit creates an isolated Conda environment, fetches VillanDiffusion, prepares model/data caches, and runs conditional training through Slurm. It was inspected and syntax-checked locally, but has not been installed or run on Pitzer. The short jobs below are the runtime validation.

## 1. Upload and configure

Upload pitzer-setup.tar.gz using OSC OnDemand Files to your home directory. Open Pitzer Shell Access and run:

```bash
cd "$HOME"
tar -xzf pitzer-setup.tar.gz
cd pitzer-setup
mkdir -p logs
```

The supplied settings.sh uses `$HOME/villandiffusion` for the environment, repository, caches, and runs. For the initial setup this is convenient. If you have an approved project-storage directory, edit VD_ROOT in settings.sh to a personal subdirectory there before submitting jobs. All jobs source the same file. Keep the chosen directory stable after installing Conda: Conda environments should not simply be moved.

Check your OSC storage quota before downloading weights or launching a full run. Full Accelerator checkpoints can include the entire UNet, so ten checkpoints can consume tens of GB in addition to caches. This kit retains all checkpoints; it does not delete them automatically. Node-local $TMPDIR is not used for durable results.

## 2. Create the environment and fetch the repository

```bash
sbatch install.slurm
squeue -u "$USER"
```

This CPU job performs, in order:

1. Load your available `miniconda3/24.1.2-py310` module.
2. Create an independent Python 3.8.18 environment at `$VD_ROOT/env`.
3. Clone IBM/VillanDiffusion and select commit `d010b7dce48b40c696e27d915c18625e280c35a2`.
4. Install PyTorch 1.13.1 + CUDA 11.6, torchvision 0.14.1, conditional dependencies, and the upstream-referenced Diffusers fork commit.
5. Apply the checkpoint naming fix and run dependency/import checks.
6. Record package versions, source commit, and local patch under `$VD_ROOT/provenance`.

The module's `py310` suffix describes the base Conda interpreter. It does not prevent creating a Python 3.8 environment. Python 3.8 is chosen for the repository's older dependency stack. The patch release is newer than the README's Python 3.8.5. PyTorch 1.13.1 follows requirements.txt; the README lists still older versions. This is a compatibility starting point, not a claim of an exact original environment.

Check the job's actual numeric ID:

```bash
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed
tail -n 40 logs/vd-install-JOB_ID.out
tail -n 40 logs/vd-install-JOB_ID.err
```

Continue after `INSTALL PASSED` and COMPLETED / 0:0. If installation fails, share the last error block; do not replace the pinned stack with the latest package versions. These jobs need outbound package/model download access from OSC. If OSC blocks a host or Conda asks for terms acceptance, resolve that specific message before resubmitting.

To activate the environment in any later Pitzer shell:

```bash
cd "$HOME/pitzer-setup"
source settings.sh
module load miniconda3/24.1.2-py310
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$VD_ENV"
python --version
cd "$VD_REPO"
```

Do not run upstream install.sh: it contains system administration and author-specific server setup. This kit uses a smaller conditional-training dependency set and records transitive versions after installation. It does not configure FID/ASR evaluation yet.

## 3. Prepare Stable Diffusion and the dataset

```bash
cd "$HOME/pitzer-setup"
sbatch prepare.slurm
```

Wait for `PREPARATION PASSED` and a successful job exit. This downloads and checks the Stable Diffusion v1.4 model components and Pokemon Caption dataset using CPU resources. The model revision is recorded for subsequent training. A dataset cache fingerprint is recorded, but the dataset loader remains the original repository implementation; an immutable dataset revision must also be captured when finalizing the full reproduction.

If Hugging Face reports that authentication is required, activate the environment as above and run `huggingface-cli login` privately in your OSC shell. Complete any required model-access steps on Hugging Face, then retry. Do not paste tokens into scripts or chat.

Pokemon Caption is the initial example because upstream downloads it directly. CelebA-HQ-Dialog instead expects its prepared files under `datasets/CelebA-Dialog (HQ)` relative to the repository. Switching to that experiment requires obtaining and preparing that dataset first.

## 4. Run 100 steps on a 32 GB V100

```bash
cd "$HOME/pitzer-setup"
sbatch train.slurm
```

The job uses account pwsu0523, Pitzer's gpu-exp partition, one V100 32 GB, four CPU cores, 32 GB system RAM, and a one-hour time limit. It first checks an actual CUDA matrix multiplication, then trains with batch size 1, fp16, LoRA rank 4, and gradient checkpointing. The default run uses Pokemon Caption, CAT target, and the latte coffee trigger. This is one configuration, not a replication of every result in the paper.

Results go under `$VD_ROOT/runs/pokemon-smoke`. Expect checkpoint-50, checkpoint-100, loss logs, and the final LoRA adapter. The 100-step run uses the paper's 500 warm-up steps, so it checks execution and checkpointing, not convergence or metric quality.

## 5. Verify resume before a long job

After the 100-step smoke test succeeds, rerun its last 50 steps from checkpoint-50 using the same training horizon:

```bash
sbatch train.slurm pokemon-smoke 100 50 checkpoint-50
```

This intentionally updates the smoke run's later checkpoint and final adapter. The log must show `Resuming from checkpoint checkpoint-50` and complete the remaining steps. The provided source patch changes the saved folder from checkpoint to checkpoint-<step>, and only selects completed folders for automatic resume. The wrapper requires an explicit checkpoint folder. Resume restores Accelerator state, but equivalence to an uninterrupted stochastic data order has not been established.

## 6. Start the full training configuration

After the environment, downloads, GPU smoke test, and resume test succeed:

```bash
sbatch --time=24:00:00 train.slurm pokemon-latte-seed0 50000 5000
```

The 24-hour value is an initial resource request, not a runtime estimate. Use observed step time to adjust it. This starts a separate run with 50,000 total steps and saves every 5,000 steps. If it reaches walltime, resume the same run from its most recent complete numbered checkpoint, keeping the total steps and schedule unchanged. Example, only if checkpoint-10000 exists and contains osc-complete:

```bash
sbatch --time=24:00:00 train.slurm pokemon-latte-seed0 50000 5000 checkpoint-10000
```

Do not submit two jobs that write to the same run directory simultaneously. Slurm keeps jobs running after you disconnect, but does not automatically extend walltime, save model state, or resume a failed run. This kit does not automatically resubmit jobs. It may lose work since the last checkpoint if interrupted.

Monitor with `squeue -u "$USER"`, `sacct -j JOB_ID`, and `tail -f logs/vd-conditional-JOB_ID.out`. Use `scancel JOB_ID` only to intentionally stop a job. You can close the browser or laptop after sbatch returns a job ID.

The next reproduction stage is matching the clean baseline, evaluation captions, sampler, MSE success threshold, and multiple seeds. Low FID and high threshold-based attack success are the intended directions; finishing training alone does not establish those results.

Sources: [conditional code](https://github.com/IBM/VillanDiffusion/blob/main/viallanDiffusion_conditional.py), [upstream dependencies](https://github.com/IBM/VillanDiffusion/blob/main/requirements.txt), [Diffusers pin](https://github.com/IBM/VillanDiffusion/blob/main/requirement.txt), [PyTorch version instructions](https://pytorch.org/get-started/previous-versions/), [Pitzer GPU partitions](https://www.osc.edu/resources/technical_support/supercomputers/pitzer/batch_limit_rules).

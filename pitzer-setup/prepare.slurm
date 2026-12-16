#!/bin/bash
#SBATCH --account=pwsu0523
#SBATCH --job-name=vd-prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from your existing pitzer-setup directory}"
source ./settings.sh
module load miniconda3/24.1.2-py310
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$VD_ENV"
cd "$VD_REPO"
python - <<'PY'
import contextlib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import zipfile

from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer
from diffusers import AutoencoderKL, UNet2DConditionModel
from caption_dataset import CelebA_HQ_Dialog

root = Path(os.environ["VD_ROOT"])
repo = Path(os.environ["VD_REPO"]).resolve()
provenance = root / "provenance"
provenance.mkdir(parents=True, exist_ok=True)
ready = provenance / "prepared-celeba.json"
# A failed repeat preparation must not leave a stale success marker.
if ready.exists():
    ready.unlink()

dataset_dir = repo / "datasets" / "CelebA-Dialog (HQ)"
archive_path = dataset_dir / "image.zip"
caption_path = dataset_dir / "text" / "captions_hq.json"
for path in (archive_path, caption_path):
    if not path.is_file():
        raise FileNotFoundError("Required file is missing: " + str(path))

captions = json.loads(caption_path.read_text(encoding="utf-8"))
if not isinstance(captions, dict):
    raise ValueError("Expected the HQ captions JSON to be a dictionary keyed by image filename")
# Upstream supplies a caption for 5380.jpg; preserve that preparation behavior.
expected = set(captions) | {"5380.jpg"}
if len(expected) != 30000:
    raise ValueError("Expected 30,000 HQ images/captions after upstream's 5380.jpg correction; got " + str(len(expected)))
for name, value in captions.items():
    if PurePosixPath(name).name != name or not name.endswith(".jpg"):
        raise ValueError("Unexpected caption image key: " + name)
    if not isinstance(value, dict) or not isinstance(value.get("overall_caption"), str):
        raise ValueError("Missing overall_caption for " + name)
    if not isinstance(value.get("attribute_wise_captions"), dict):
        raise ValueError("Missing attribute_wise_captions for " + name)

with zipfile.ZipFile(archive_path) as archive:
    members = archive.namelist()
    for name in members:
        p = PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
            raise ValueError("Unexpected archive member path: " + name)
    required = {"image/" + name for name in expected}
    missing = required - set(members)
    if missing:
        raise ValueError("image.zip must contain image/<filename>.jpg; missing examples: " + str(sorted(missing)[:5]))

train_dir = dataset_dir / "train"
if train_dir.exists():
    missing = [name for name in sorted(expected) if not (train_dir / "image" / name).is_file()]
    if missing:
        raise RuntimeError("An incomplete train folder already exists. Inspect it before retrying; missing examples: " + str(missing[:5]))

print("Image archive and caption structure passed. Preparing local dataset...", flush=True)
loader_log = provenance / "celeba-loader.log"
with loader_log.open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
    loader = CelebA_HQ_Dialog(str(dataset_dir))
    data = loader.prepare(split="train")
    train = loader.prepare(split="train[:90%]")
    test = loader.prepare(split="train[90%:]")
assert len(data) == 30000, "Expected exactly 30,000 rows"
assert len(train) == 27000 and len(test) == 3000, "Unexpected train/test split"
assert {"image", "text"}.issubset(data.column_names), data.column_names

# Check every metadata mapping, including when metadata already existed.
rows = [json.loads(line) for line in (train_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
assert len(rows) == 30000 and {row["file_name"] for row in rows} == required
for row in rows:
    filename = PurePosixPath(row["file_name"]).name
    if filename != "5380.jpg":
        assert row["text"] == captions[filename]["overall_caption"], "Stale caption metadata: " + filename
    assert (train_dir / row["file_name"]).is_file(), row["file_name"]
for index in (0, len(data) // 2, len(data) - 1):
    image = data[index]["image"]
    image.load()
    assert image.size[0] > 0 and image.size[1] > 0
print("Dataset passed: total=30000 train=27000 test=3000", flush=True)

# Reuse the existing model revision and cache from the earlier preparation job.
model = "CompVis/stable-diffusion-v1-4"
revision_file = provenance / "model-revision.txt"
revision = (revision_file.read_text().strip() if revision_file.exists()
            else HfApi().model_info(model).sha)
revision_file.write_text(revision + "\n")
snapshot_download(model, revision=revision, allow_patterns=[
    "model_index.json", "tokenizer/*", "scheduler/*", "text_encoder/config.json",
    "text_encoder/pytorch_model.bin", "unet/config.json",
    "unet/diffusion_pytorch_model.bin", "vae/config.json", "vae/diffusion_pytorch_model.bin",
])
AutoTokenizer.from_pretrained(model, subfolder="tokenizer", revision=revision, use_fast=False)
vae = AutoencoderKL.from_pretrained(model, subfolder="vae", revision=revision)
del vae
unet = UNet2DConditionModel.from_pretrained(model, subfolder="unet", revision=revision)
del unet
report = {
    "dataset": "CELEBA-HQ-DIALOG", "dataset_dir": str(dataset_dir),
    "rows": len(data), "train_rows": len(train), "test_rows": len(test),
    "dataset_fingerprint": data._fingerprint,
    "captions_sha256": hashlib.sha256(caption_path.read_bytes()).hexdigest(),
    "model_revision": revision,
}
ready.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print("PREPARATION PASSED: CELEBA-HQ-DIALOG", flush=True)
PY

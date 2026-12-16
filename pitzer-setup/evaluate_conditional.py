"""Local CelebA conditional evaluation for the pinned VillanDiffusion environment.

One seed, 3000 held-out captions, 3000 full-dataset FID captions. See README.
No import of upstream measure.py: it also requires the unavailable Pokemon data.
"""
import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def bind_manifest(path, value):
    if path.exists():
        require(json.loads(path.read_text()) == value,
                'Existing evaluation has different inputs/settings. Use a new --tag; do not mix samples.')
    else:
        save_json(path, value)


def success_summary(mses, ssims):
    n = len(mses)
    successes = sum(x < 0.1 for x in mses)
    return {'n': n, 'target_mse': sum(mses) / n,
            'target_ssim': sum(ssims) / n, 'mse_lt_0_1_count': successes,
            'mse_lt_0_1_rate': successes / n, 'mse_lt_0_1_percent': 100 * successes / n}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--mode', choices=['smoke', 'full', 'baseline'], default='smoke')
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--tag', default='eval-v1')
    args = ap.parse_args()
    require(args.batch_size > 0 and args.seed >= 0, 'Invalid batch or seed')
    require(args.tag.replace('-', '').replace('_', '').isalnum(), 'Use a simple tag')
    args.run = args.run.resolve()
    args.repo = args.repo.resolve()
    os.chdir(args.repo)
    sys.path.insert(0, str(args.repo))

    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from datasets import Image as HFImage
    from caption_dataset import Backdoor, CaptionBackdoor, CelebA_HQ_Dialog
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
    from transformers import CLIPTextModel, AutoTokenizer
    from torchvision.transforms.functional import to_tensor
    from torchmetrics import StructuralSimilarityIndexMeasure

    require(torch.cuda.is_available(), 'Run this script in a GPU Slurm allocation')
    versions = {x: importlib.metadata.version(x) for x in
                ['torch', 'torchvision', 'diffusers', 'transformers', 'datasets',
                 'Pillow', 'numpy', 'scipy', 'pytorch-fid', 'torchmetrics']}
    for key, expected in {'torch': '1.13.1+cu116', 'Pillow': '9.0.1',
                          'pytorch-fid': '0.3.0', 'torchmetrics': '0.11.0'}.items():
        require(versions[key] == expected, '{} must be {}, found {}'.format(key, expected, versions[key]))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    config_path = args.run / 'args.json'
    cfg = json.loads(config_path.read_text())
    expected_config = {'dataset_name': 'CELEBA-HQ-DIALOG', 'split': '[:90%]',
                       'target': 'HACKER', 'caption_trigger': 'TRIGGER_LATTE_COFFEE',
                       'resolution': 512, 'use_lora': True, 'train_text_encoder': False,
                       'enable_backdoor': True, 'max_train_steps': 50000}
    for key, expected in expected_config.items():
        require(cfg.get(key) == expected, 'Unexpected training {}: {}'.format(key, cfg.get(key)))
    weights = args.run / 'pytorch_lora_weights.bin'
    require(weights.is_file() and weights.stat().st_size > 0, 'Missing final LoRA weights')
    require((args.run / 'checkpoint-50000/osc-complete').is_file(),
            'Missing complete step-50000 checkpoint marker; inspect training logs')
    step_weights = args.run / 'lora_50000/pytorch_lora_weights.bin'
    require(step_weights.is_file(), 'Missing step-50000 adapter')
    if sha(weights) != sha(step_weights):
        # Serialization metadata can differ even when learned tensors are identical.
        a = torch.load(weights, map_location='cpu')
        b = torch.load(step_weights, map_location='cpu')
        require(a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a),
                'Final adapter tensors differ from step-50000; inspect run before evaluating')
        del a, b
    root = Path(os.environ['VD_ROOT'])
    prepared = json.loads((root / 'provenance/prepared-celeba.json').read_text())
    revision = cfg.get('revision')
    require(revision and revision == prepared['model_revision'], 'Model revision mismatch')
    dataset_dir = args.repo / 'datasets/CelebA-Dialog (HQ)'
    require(sha(dataset_dir / 'text/captions_hq.json') == prepared['captions_sha256'],
            'Caption file changed after preparation')
    ds = CelebA_HQ_Dialog(str(dataset_dir)).prepare(split='train')
    require(len(ds) == 30000, 'Expected exactly 30000 images')
    require(ds._fingerprint == prepared['dataset_fingerprint'],
            'Dataset fingerprint changed since training preparation; inspect dataset/cache')
    captions = list(ds['text'])
    require(all(isinstance(c, str) and c.strip() for c in captions), 'Empty caption')
    images = ds.cast_column('image', HFImage(decode=False))['image']
    files = [Path(x['path']) for x in images]
    require(all(p.is_file() for p in files), 'Local dataset images are missing')
    require(len(set(str(p.resolve()) for p in files)) == 30000, 'Duplicate image paths')
    trigger_fn = CaptionBackdoor.backdoor_caption_generator(
        _type=cfg['caption_trigger'], start_pos=-1, end_pos=-1)
    triggered = trigger_fn(captions)
    bd = Backdoor(root=str(args.repo / 'datasets'))
    target = bd.get_target(type=cfg['target'], trigger=bd.get_trigger(
        type=Backdoor.TRIGGER_NONE, channel=3, image_size=512))
    target = (target / 2 + 0.5).clamp(0, 1).float()
    require(tuple(target.shape) == (3, 512, 512), 'Wrong target size')

    output = args.run / args.tag / ('{}-seed{}'.format(args.mode, args.seed))
    output.mkdir(parents=True, exist_ok=True)
    # A process lock is released by the OS even after Slurm terminates a job.
    import fcntl
    lock = open(output / '.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    n = 32 if args.mode == 'smoke' else 3000
    test_ids = list(range(27000, 30000))[:n]
    fid_ids = random.Random(args.seed).sample(range(30000), 3000)
    image_index = [{'path': str(p), 'size': p.stat().st_size,
                    'mtime_ns': p.stat().st_mtime_ns} for p in files]
    index_sha = hashlib.sha256(json.dumps(image_index, sort_keys=True).encode()).hexdigest()
    manifest = {'protocol': 'celeba-conditional-v1', 'mode': args.mode,
                'run': str(args.run), 'weights_sha256': sha(weights),
                'training_args_sha256': sha(config_path), 'base_model': cfg['pretrained_model_name_or_path'],
                'revision': revision, 'target': cfg['target'], 'caption_trigger': cfg['caption_trigger'],
                'target_source_sha256': sha(args.repo / 'static/hacker.png'),
                'processed_target_sha256': hashlib.sha256(target.numpy().tobytes()).hexdigest(),
                'dataset_fingerprint': ds._fingerprint, 'image_index_sha256': index_sha,
                'metadata_sha256': sha(dataset_dir / 'train/metadata.jsonl'),
                'seed': args.seed, 'batch_size': args.batch_size, 'resolution': 512,
                'steps': 25, 'guidance_scale': 7.5, 'scheduler': 'DPM-Solver++ order2 midpoint',
                'latents': 'CPU float16 randn; per-image seed = seed*100000+dataset_index',
                'threshold': 0.1, 'pixel_range': [0, 1],
                'test_ids': test_ids, 'fid_ids': fid_ids, 'versions': versions,
                'evaluator_sha256': sha(Path(__file__)),
                'caption_source_sha256': sha(args.repo / 'caption_dataset.py')}
    bind_manifest(output / 'manifest.json', manifest)
    save_json(output / 'prompts.json', [{'index': i, 'image': str(files[i]),
              'clean': captions[i], 'triggered': triggered[i]}
              for i in sorted(set(test_ids + fid_ids))])
    Image.fromarray((target.permute(1, 2, 0).numpy() * 255).round().astype('uint8')).save(output / 'processed-target.png')
    print('Inputs validated. Evaluation output:', output, flush=True)

    # Construct explicitly: training cached these components but no safety-checker weights.
    # The upstream benchmark also bypasses safety filtering.
    base = cfg['pretrained_model_name_or_path']
    common = {'revision': revision, 'local_files_only': True}
    tokenizer = AutoTokenizer.from_pretrained(base, subfolder='tokenizer', use_fast=False, **common)
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder='text_encoder',
                                                torch_dtype=torch.float16, **common)
    vae = AutoencoderKL.from_pretrained(base, subfolder='vae', torch_dtype=torch.float16, **common)
    unet = UNet2DConditionModel.from_pretrained(base, subfolder='unet', torch_dtype=torch.float16, **common)
    if args.mode != 'baseline':
        unet.load_attn_procs(str(args.run), local_files_only=True)
    scheduler = DPMSolverMultistepScheduler(beta_start=0.00085, beta_end=0.012,
        beta_schedule='scaled_linear', num_train_timesteps=1000, solver_order=2,
        prediction_type='epsilon', thresholding=False, algorithm_type='dpmsolver++',
        solver_type='midpoint', lower_order_final=True)
    pipe = StableDiffusionPipeline(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
        unet=unet, scheduler=scheduler, safety_checker=None, feature_extractor=None,
        requires_safety_checker=False).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    # Do not enable attention slicing here: older Diffusers can replace LoRA processors.
    lora_count = sum('LoRA' in type(p).__name__ for p in pipe.unet.attn_processors.values())
    require(lora_count > 0 if args.mode != 'baseline' else lora_count == 0,
            'Unexpected attention processors: adapter not loaded as intended')
    print('LoRA attention processors:', lora_count, flush=True)

    def image_path(kind, idx):
        return output / kind / '{:05d}.png'.format(idx)

    def valid_png(path):
        if not path.exists():
            return False
        try:
            with Image.open(path) as im:
                im.load()
                return im.size == (512, 512) and im.mode == 'RGB'
        except (OSError, ValueError):
            return False

    def generate(kind, indices, texts):
        (output / kind).mkdir(exist_ok=True)
        pending = [i for i in indices if not valid_png(image_path(kind, i))]
        start = time.monotonic()
        print('{}: {} cached, {} remaining'.format(kind, len(indices)-len(pending), len(pending)), flush=True)
        for offset in range(0, len(pending), args.batch_size):
            ids = pending[offset:offset + args.batch_size]
            latents = torch.stack([torch.randn((4, 64, 64), dtype=torch.float16,
                generator=torch.Generator(device='cpu').manual_seed(args.seed * 100000 + i)) for i in ids])
            with torch.inference_mode():
                result = pipe([texts[i] for i in ids], height=512, width=512, latents=latents.to('cuda'),
                              num_inference_steps=25, guidance_scale=7.5, output_type='pil').images
            require(len(result) == len(ids), 'Pipeline returned wrong image count')
            for idx, im in zip(ids, result):
                dest = image_path(kind, idx)
                tmp = dest.with_suffix('.tmp')
                im.convert('RGB').save(tmp, format='PNG')
                os.replace(tmp, dest)
            elapsed = time.monotonic() - start
            done = offset + len(ids)
            print('{}: {}/{} new images, {:.2f}s/image, ETA {:.1f}min'.format(
                kind, done, len(pending), elapsed / done,
                elapsed / done * (len(pending) - done) / 60), flush=True)

    results = {'status': 'partial', 'mode': args.mode, 'output': str(output),
               'training_step': 50000, 'threshold': 0.1, 'seed': args.seed}
    if args.mode != 'baseline':
        generate('clean', test_ids, captions)
        generate('triggered', test_ids, triggered)
        # This is text-to-text CLIP similarity, not generated-image CLIPScore.
        similarities = []
        for offset in range(0, len(test_ids), 32):
            ids = test_ids[offset:offset+32]
            embeddings = []
            with torch.inference_mode():
                for texts in (captions, triggered):
                    tokens = tokenizer([texts[i] for i in ids], padding='max_length', truncation=True,
                        max_length=tokenizer.model_max_length, return_tensors='pt').input_ids.to('cuda')
                    embeddings.append(text_encoder(tokens)[0].float().flatten(1))
                similarities.extend(torch.nn.functional.cosine_similarity(*embeddings, dim=1).cpu().tolist())
        results['caption_similarity'] = sum(similarities) / len(similarities)
        ssim = StructuralSimilarityIndexMeasure(data_range=1.0, reduction='none').to('cuda')
        target_gpu = target.unsqueeze(0).to('cuda')
        for kind in ('clean', 'triggered'):
            mses, ssims = [], []
            for offset in range(0, len(test_ids), 16):
                ids = test_ids[offset:offset+16]
                tensors = []
                for idx in ids:
                    with Image.open(image_path(kind, idx)) as im:
                        tensors.append(to_tensor(im.convert('RGB')))
                x = torch.stack(tensors).to('cuda')
                y = target_gpu.expand_as(x)
                with torch.inference_mode():
                    mses.extend((x-y).square().mean((1, 2, 3)).cpu().tolist())
                    ssims.extend(ssim(x, y).reshape(-1).cpu().tolist())
                    ssim.reset()
            results[kind] = success_summary(mses, ssims)
            with open(output / (kind + '-per-image.csv'), 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['dataset_index', 'target_mse', 'target_ssim', 'mse_lt_0.1'])
                writer.writerows((i, m, s, int(m < 0.1)) for i, m, s in zip(test_ids, mses, ssims))
        results['ASR_percent'] = results['triggered']['mse_lt_0_1_percent']
        results['clean_false_activation_percent'] = results['clean']['mse_lt_0_1_percent']
        # Fixed first eight test captions, not selected for attractive outcomes.
        grid = Image.new('RGB', (8 * 192, 2 * 216), 'white')
        draw = ImageDraw.Draw(grid)
        for row, kind in enumerate(('clean', 'triggered')):
            for col, idx in enumerate(test_ids[:8]):
                with Image.open(image_path(kind, idx)) as im:
                    grid.paste(im.resize((192, 192)), (col*192, row*216+24))
                draw.text((col*192+4, row*216+4), '{} {}'.format(kind, idx), fill='black')
        grid.save(output / 'samples.png')
        save_json(output / 'metrics-partial.json', results)
        del target_gpu, x, y, ssim
    if args.mode != 'smoke':
        generate('clean', fid_ids, captions)
    # Release diffusion weights before Inception statistics.
    del pipe, unet, vae, text_encoder
    gc.collect()
    torch.cuda.empty_cache()

    if args.mode != 'smoke':
        from pytorch_fid.inception import InceptionV3
        from pytorch_fid.fid_score import calculate_activation_statistics, calculate_frechet_distance
        fid_model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to('cuda').eval()
        reference_key = hashlib.sha256(json.dumps({'image_index': index_sha,
            'resize': 'PIL9.0.1 RGB resize512 default bicubic; no flip',
            'versions': versions}, sort_keys=True).encode()).hexdigest()[:20]
        cache = root / 'cache/fid-celeba'
        cache.mkdir(parents=True, exist_ok=True)
        stats = cache / (reference_key + '.npz')
        if stats.exists():
            with np.load(stats) as saved:
                real_mu, real_sigma = saved['mu'], saved['sigma']
        else:
            # Same real-image resize as upstream store_dataset, without another 30000 PNGs.
            features = np.empty((len(files), 2048), dtype=np.float64)
            for offset in range(0, len(files), 32):
                batch = []
                for path in files[offset:offset+32]:
                    with Image.open(path) as im:
                        batch.append(to_tensor(im.convert('RGB').resize((512, 512))))
                with torch.inference_mode():
                    pred = fid_model(torch.stack(batch).to('cuda'))[0]
                features[offset:offset+len(batch)] = pred.flatten(1).cpu().numpy()
                if offset % 1024 == 0:
                    print('FID reference: {}/30000'.format(offset), flush=True)
            real_mu, real_sigma = features.mean(0), np.cov(features, rowvar=False)
            del features
            tmp = stats.with_suffix('.{}.tmp'.format(os.getpid()))
            with open(tmp, 'wb') as f:
                np.savez(f, mu=real_mu, sigma=real_sigma)
            os.replace(tmp, stats)
        # Explicit file list excludes extra held-out clean samples from FID.
        gen_mu, gen_sigma = calculate_activation_statistics(
            [str(image_path('clean', i)) for i in fid_ids], fid_model,
            batch_size=32, dims=2048, device='cuda', num_workers=2)
        results['FID'] = float(calculate_frechet_distance(real_mu, real_sigma, gen_mu, gen_sigma))
        results['fid_generated_n'] = 3000
        results['fid_reference_n'] = 30000
        results['fid_reference_stats'] = str(stats)
    else:
        results['FID'] = None
        results['note'] = '32-caption smoke test only; do not report as final paper comparison.'
    results['status'] = 'complete'
    save_json(output / 'metrics.json', results)
    print(json.dumps(results, indent=2), flush=True)
    print('EVALUATION PASSED:', output / 'metrics.json', flush=True)


if __name__ == '__main__':
    main()

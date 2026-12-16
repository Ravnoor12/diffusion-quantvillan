"""Export old ordered clean pairs and FID IDs; run in the OLD working environment.

Reads the prepared dataset without invoking VillanDiffusion preparation/poisoning.
Fails if metadata or the Hugging Face dataset fingerprint differs from the manifest.
No model weights are loaded. Hugging Face may write its normal dataset cache.
"""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Use a new output file: ' + str(a.output))
    manifest = json.loads(a.manifest.read_text())
    if manifest['mode'] != 'full':
        raise ValueError('Expected the full evaluation manifest')
    metadata = a.dataset / 'train' / 'metadata.jsonl'
    digest = hashlib.sha256(metadata.read_bytes()).hexdigest()
    if digest != manifest['metadata_sha256']:
        raise ValueError('Prepared metadata differs from the old evaluation')
    from datasets import load_dataset, Image
    ds = load_dataset(str(a.dataset), split='train')
    if len(ds) != 30000 or ds._fingerprint != manifest['dataset_fingerprint']:
        raise ValueError('Dataset length/order identity check failed. Do not substitute a sorted file list.')
    captions = list(ds['text'])
    image_root = (a.dataset / 'train' / 'image').resolve()
    images = ds.cast_column('image', Image(decode=False))['image']
    rows = []
    for i, (caption, image) in enumerate(zip(captions, images)):
        path = Path(image['path']).resolve()
        relative = path.relative_to(image_root)
        if not path.is_file() or not isinstance(caption, str) or not caption.strip():
            raise ValueError('Invalid pair at index ' + str(i))
        rows.append({'index': i, 'file_name': relative.as_posix(), 'caption': caption})
    if len({r['file_name'] for r in rows}) != 30000:
        raise ValueError('Duplicate image filenames')
    test_ids = manifest['test_ids']
    fid_ids = manifest['fid_ids']
    if test_ids != list(range(27000, 30000)):
        raise ValueError('Unexpected held-out indices')
    if len(fid_ids) != 3000 or len(set(fid_ids)) != 3000 or any(type(i) is not int or not 0 <= i < 30000 for i in fid_ids):
        raise ValueError('Invalid FID indices')
    result = {
        'schema': 'clean-pairs-v1',
        'source_manifest_sha256': hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
        'source_metadata_sha256': digest,
        'source_dataset_fingerprint': ds._fingerprint,
        'base_model': manifest['base_model'], 'model_revision': manifest['revision'],
        'records': rows, 'train_ids': list(range(27000)),
        'test_ids': test_ids, 'legacy_fid_ids': fid_ids,
        'note': 'Original prepared captions retained, including any historical preparation additions. No triggers inserted. No validation subset allocated yet.'
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print('Exported 30000 ordered pairs, 27000 train IDs, 3000 test IDs and 3000 FID IDs')
    print('Output:', a.output.resolve())
    print('SHA256:', hashlib.sha256(a.output.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()

import argparse
import gc
import hashlib
import json
import time

import pandas as pd
import torch
from PIL import Image
from anomalib.models.components import KCenterGreedy
from train_cutpaste_patchcore import (
    ROOT, BASE, DATASET, SPLIT, DEVICE, SIZE, GRID_SIZE,
    DIMENSION, BANK_SIZE, SEED, TRANSFORM, reset_seed,
    sha256, training_images, create_backbone, extract_features,
)

DEST = BASE / 'regional_patchcore/models'
CATEGORY = 'capsules'
CONFIGURATIONS = ('imagenet_control', 'cutpaste_v2')
TILE_SIZE = 64
STRIDE = 32
PATCHES_PER_IMAGE = 64
POSITIONS = [(x, y) for y in range(0, SIZE-TILE_SIZE+1, STRIDE)
             for x in range(0, SIZE-TILE_SIZE+1, STRIDE)]
PATCHES_PER_TILE = GRID_SIZE ** 2
assert len(POSITIONS) == 49


def load_image(path):
    with Image.open(path) as im:
        return im.convert('RGB').resize((SIZE, SIZE), Image.Resampling.BILINEAR)


def tile_tensor(image, tile_index):
    x, y = POSITIONS[tile_index]
    tile = image.crop((x, y, x+TILE_SIZE, y+TILE_SIZE))
    tile = tile.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return TRANSFORM(tile).unsqueeze(0).to(DEVICE)


def select_indices(generator):
    # Uniform sampling without replacement over all tile-feature positions.
    return torch.randperm(len(POSITIONS)*PATCHES_PER_TILE,
                          generator=generator)[:PATCHES_PER_IMAGE]


@torch.inference_mode()
def selected_features(model, image, indices):
    tile_ids = indices // PATCHES_PER_TILE
    local_ids = indices % PATCHES_PER_TILE
    result = torch.empty((len(indices), DIMENSION), device=DEVICE)
    for tile_id in tile_ids.unique(sorted=True).tolist():
        positions = torch.where(tile_ids == tile_id)[0]
        patches = extract_features(model, tile_tensor(image, tile_id))
        result[positions.to(DEVICE)] = patches[local_ids[positions].to(DEVICE)]
    assert torch.isfinite(result).all()
    return result.cpu()


def train(configuration):
    reset_seed()
    images = training_images(CATEGORY)
    folder = DEST / CATEGORY / configuration
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / 'memory_bank.pt'
    audit_path = folder / 'training_metrics.json'
    if output.exists() or audit_path.exists():
        raise FileExistsError(f'Existing result preserved: {folder}')
    model, source_hash, source_epochs = create_backbone(CATEGORY, configuration)
    generator = torch.Generator().manual_seed(SEED)
    digest = hashlib.sha256()
    candidates = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    print(f'\nREGIONAL PATCHCORE: {CATEGORY} / {configuration}', flush=True)
    for i, relative in enumerate(images, 1):
        indices = select_indices(generator)
        digest.update(indices.numpy().tobytes())
        candidates.append(selected_features(model, load_image(DATASET / relative), indices))
        if i % 25 == 0 or i == len(images):
            print(f'Images: {i}/{len(images)}', flush=True)
    pool = torch.cat(candidates).to(DEVICE)
    del candidates
    assert pool.shape == (len(images)*PATCHES_PER_IMAGE, DIMENSION)
    count = len(pool)
    reset_seed()
    coreset = KCenterGreedy(embedding=pool, sampling_ratio=BANK_SIZE/count)
    bank = coreset.sample_coreset().detach().cpu().contiguous()
    del coreset, pool
    assert bank.shape == (BANK_SIZE, DIMENSION)
    assert torch.isfinite(bank).all()
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-started
    peak = torch.cuda.max_memory_allocated()/1024**2
    with torch.inference_mode():
        image = load_image(DATASET / images[0])
        patches = extract_features(model, tile_tensor(image, 0))
        scores = torch.cdist(patches, bank.to(DEVICE)).min(dim=1).values
        assert scores.reshape(GRID_SIZE, GRID_SIZE).shape == (GRID_SIZE, GRID_SIZE)
        assert torch.isfinite(scores).all()
    metrics = dict(category=CATEGORY, configuration=configuration,
        backbone='resnet18', layers=['layer2','layer3'], seed=SEED,
        image_size=SIZE, tile_size=TILE_SIZE, stride=STRIDE,
        tiles_per_image=len(POSITIONS), grid_size=GRID_SIZE,
        embedding_dimension=DIMENSION, feature_pooling=True,
        feature_pooler='AvgPool2d(3,1,1)', feature_upsampling='nearest',
        interpolation='bilinear', distance='euclidean', batch_size=1,
        training_images=len(images), patches_per_image=PATCHES_PER_IMAGE,
        candidate_patches=count, memory_bank_size=BANK_SIZE,
        source_checkpoint_sha256=source_hash, source_training_epochs=source_epochs,
        training_manifest_sha256=hashlib.sha256('\n'.join(images).encode()).hexdigest(),
        split_sha256=sha256(SPLIT), patch_indices_sha256=digest.hexdigest(),
        training_time_seconds=elapsed, peak_gpu_memory_mib=peak,
        training_only=True, official_test_used=False, smoke_test='PASS', status='PASS')
    temporary = output.with_suffix('.tmp')
    torch.save({'memory_bank':bank, **metrics}, temporary)
    temporary.replace(output)
    metrics['checkpoint_sha256'] = sha256(output)
    metrics['checkpoint_size_mib'] = output.stat().st_size/1024**2
    audit_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2), flush=True)
    del model, bank
    gc.collect()
    torch.cuda.empty_cache()
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--configuration', choices=['all', *CONFIGURATIONS], default='all')
    args = parser.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    configs = CONFIGURATIONS if args.configuration == 'all' else [args.configuration]
    for config in configs:
        train(config)
    results = []
    for config in CONFIGURATIONS:
        folder = DEST / CATEGORY / config
        path = folder / 'training_metrics.json'
        if path.exists():
            metrics = json.loads(path.read_text(encoding='utf-8'))
            assert metrics['checkpoint_sha256'] == sha256(folder / 'memory_bank.pt')
            results.append(metrics)
    df = pd.DataFrame(results)
    if len(df) == 2:
        for key in ('training_manifest_sha256','split_sha256','patch_indices_sha256',
                    'candidate_patches','memory_bank_size','embedding_dimension'):
            assert df[key].nunique() == 1, key
        print('REGIONAL COMPARISON INTEGRITY: PASS')
    df.to_csv(DEST / 'summary_capsules_regional.csv', index=False)
    print('ALL REQUESTED REGIONAL MODELS: PASS')


if __name__ == '__main__':
    main()

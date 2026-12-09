import csv
from pathlib import Path
import inspect_tiled_images
import gc
import hashlib
import json
import random
import time

import numpy as np
import torch
from PIL import Image
from anomalib.models import Patchcore
from controlled_common import OUT, VISA_ROOT, SPLITS_PATH, DEVICE, preprocess
from inspect_tiled_images import extract_tiles, IMAGE_SIZE, OVERLAP

SEED = 42
BANK = 2048
PATCHES = 16
DEST = OUT / 'tiled_exploratory' / 'models'
COUNTS = {'capsules': 433, 'pcb1': 723}


def reset_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(category, rows):
    assert DEVICE == 'cuda', 'CUDA required for this experiment'
    assert IMAGE_SIZE == 256 and OVERLAP == .25
    paths = sorted(r['image'] for r in rows if r['object'] == category and r['split'] == 'train' and r['label'] == 'normal')
    assert len(paths) == len(set(paths)) == COUNTS[category]
    assert all((VISA_ROOT / p).is_file() for p in paths)
    folder = DEST / category
    folder.mkdir(parents=True, exist_ok=True)
    reset_seed()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = Patchcore(backbone='wide_resnet50_2', layers=['layer2','layer3'], pre_trained=True, coreset_sampling_ratio=.1, num_neighbors=9, pre_processor=False, post_processor=False, evaluator=False, visualizer=False).to(DEVICE).eval()
    generator = torch.Generator().manual_seed(SEED)
    pool = []
    digest = hashlib.sha256()
    with torch.no_grad():
        for i, path in enumerate(paths, 1):
            with Image.open(VISA_ROOT / path) as source:
                boxes, tiles = extract_tiles(source.convert('RGB'))
            assert len(tiles) == 4
            for tile in tiles:
                tensor = preprocess(tile, IMAGE_SIZE)
                features = model.model.feature_extractor(tensor)
                embedding = model.model.generate_embedding(features)
                assert embedding.shape == (1,1536,32,32), embedding.shape
                flat = embedding.permute(0,2,3,1).reshape(-1,1536)
                idx = torch.randperm(1024, generator=generator)[:PATCHES]
                digest.update(idx.numpy().tobytes())
                pool.append(flat[idx.to(DEVICE)].cpu())
            if i % 50 == 0 or i == len(paths):
                print(f'{category}: {i}/{len(paths)} images', flush=True)
    candidates = torch.cat(pool)
    del pool
    assert candidates.shape == (len(paths)*64,1536)
    assert torch.isfinite(candidates).all()
    reset_seed()
    model.model.embedding_store = [candidates.to(DEVICE)]
    with torch.no_grad():
        model.model.subsample_embedding(BANK / len(candidates))
    bank = model.model.memory_bank.detach().cpu().contiguous()
    assert bank.shape == (BANK,1536) and torch.isfinite(bank).all()
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated()/1024**2
    metadata = dict(category=category, model='tiled', seed=SEED, backbone='wide_resnet50_2', layers=['layer2','layer3'], image_size=IMAGE_SIZE, interpolation='bilinear', overlap=OVERLAP, tile_count=4, patches_per_tile=PATCHES, training_images=len(paths), candidate_patches=len(candidates), memory_bank_size=BANK, embedding_dimension=1536, batch_size=1, training_manifest_sha256=hashlib.sha256('\n'.join(paths).encode()).hexdigest(), patch_indices_sha256=digest.hexdigest(), tile_code_sha256=sha(Path(inspect_tiled_images.__file__)), training_time_seconds=elapsed, peak_gpu_memory_mb=peak, device=DEVICE)
    checkpoint = folder / 'tiled_memory_bank.pt'
    torch.save(dict(metadata, memory_bank=bank), checkpoint)
    metadata['checkpoint_sha256'] = sha(checkpoint)
    (folder/'tiled_training_metrics.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata, indent=2), flush=True)
    print(f'{category}: TRAINING PASS', flush=True)
    del model, candidates, bank, features, embedding, flat, tensor
    gc.collect()
    torch.cuda.empty_cache()


def main():
    with SPLITS_PATH.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for category in COUNTS:
        train(category, rows)
    print('TILED TRAINING: PASS - 2 models')


if __name__ == '__main__':
    main()

from pathlib import Path
import argparse
import csv
import hashlib
import json
import random
import time

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torchvision.transforms import v2, InterpolationMode
from anomalib.models import Patchcore

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/controlled_experiment/models'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 42
SIZE = 256
BANK = 2048
PATCHES = 64
CATEGORIES = {'candle': 720, 'capsules': 433, 'pcb1': 723}
MODES = ['baseline', 'lighting', 'brightness', 'contrast', 'shadow']
LIGHTING = ['brightness_07', 'brightness_13', 'contrast_08', 'contrast_12', 'local_shadow']
RESIZE = v2.Resize((SIZE, SIZE), interpolation=InterpolationMode.BILINEAR, antialias=True)
TRANSFORM = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=[.485,.456,.406], std=[.229,.224,.225])])


def augment(image, mode, index):
    if mode == 'lighting':
        name = LIGHTING[index % len(LIGHTING)]
    elif mode == 'brightness':
        name = LIGHTING[index % 2]
    elif mode == 'contrast':
        name = LIGHTING[2 + index % 2]
    elif mode == 'shadow':
        name = 'local_shadow'
    else:
        raise ValueError(mode)
    if name.startswith('brightness'):
        return ImageEnhance.Brightness(image).enhance(.7 if name.endswith('07') else 1.3)
    if name.startswith('contrast'):
        return ImageEnhance.Contrast(image).enhance(.8 if name.endswith('08') else 1.2)
    pixels = np.asarray(image, dtype=np.float32)
    h, w = pixels.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    distance = ((xx-.75*w)/(.25*w))**2 + ((yy-.5*h)/(.4*h))**2
    factor = 1-.4*np.exp(-.5*distance)
    return Image.fromarray(np.clip(pixels*factor[...,None],0,255).astype(np.uint8))


def train(category, mode):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if DEVICE == 'cuda':
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.reset_peak_memory_stats()
    generator = torch.Generator(device='cpu').manual_seed(SEED)
    with (ROOT/'configs/splits/visa_splits_seed42.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = sorted(r['image'] for r in csv.DictReader(f) if r['object']==category and r['split']=='train' and r['label']=='normal')
    assert len(rows)==CATEGORIES[category] and len(set(rows))==len(rows)
    model = Patchcore(backbone='wide_resnet50_2', layers=['layer2','layer3'], pre_trained=True, coreset_sampling_ratio=.1, num_neighbors=9, pre_processor=False, post_processor=False, evaluator=False, visualizer=False).to(DEVICE).eval()
    def embed(image):
        tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)
        features = model.model.feature_extractor(tensor)
        e = model.model.generate_embedding(features)
        return e.permute(0,2,3,1).reshape(-1,e.shape[1])
    candidates = []
    digest = hashlib.sha256()
    start = time.perf_counter()
    with torch.inference_mode():
        for i, rel in enumerate(rows):
            with Image.open(ROOT/'datasets/VisA'/rel) as source:
                image = RESIZE(source.convert('RGB'))
            original = embed(image)
            assert original.shape[0]>=PATCHES and original.shape[1]==1536
            indices = torch.randperm(original.shape[0], generator=generator)[:PATCHES]
            digest.update(indices.numpy().tobytes())
            idx = indices.to(DEVICE)
            if mode=='baseline':
                selected = original[idx]
            else:
                modified = embed(augment(image, mode, i))
                assert modified.shape == original.shape
                selected = torch.cat([original[idx[:PATCHES//2]], modified[idx[PATCHES//2:]]])
            candidates.append(selected.cpu())
            if (i+1)%100==0 or i+1==len(rows):
                print(f'{category}/{mode}: {i+1}/{len(rows)}', flush=True)
    pool = torch.cat(candidates).to(DEVICE)
    assert pool.shape==(len(rows)*PATCHES,1536)
    # Reset global RNGs before coreset selection, independently of extraction.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if DEVICE=='cuda':
        torch.cuda.manual_seed_all(SEED)
    model.model.embedding_store = [pool]
    model.model.subsample_embedding(sampling_ratio=BANK/len(pool))
    bank = model.model.memory_bank.detach().cpu()
    assert bank.shape==(BANK,1536) and torch.isfinite(bank).all()
    if DEVICE=='cuda':
        torch.cuda.synchronize()
    metrics = dict(category=category, model=mode, seed=SEED, image_size=SIZE, interpolation='bilinear', batch_size=1, training_images=len(rows), candidate_patches=len(pool), memory_bank_size=len(bank), embedding_dimension=bank.shape[1], original_patches_per_image=PATCHES if mode=='baseline' else PATCHES//2, augmented_patches_per_image=0 if mode=='baseline' else PATCHES//2, patch_indices_sha256=digest.hexdigest(), training_manifest_sha256=hashlib.sha256('\n'.join(rows).encode()).hexdigest(), training_time_seconds=round(time.perf_counter()-start,2), peak_gpu_memory_mb=round(torch.cuda.max_memory_allocated()/1024**2,2) if DEVICE=='cuda' else 0, device=DEVICE)
    folder = OUT/category
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(dict(memory_bank=bank, backbone='wide_resnet50_2', layers=['layer2','layer3'], **metrics), folder/f'{mode}_memory_bank.pt')
    (folder/f'{mode}_training_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--category', choices=CATEGORIES, required=True)
    parser.add_argument('--mode', choices=MODES, required=True)
    args=parser.parse_args()
    train(args.category,args.mode)


"""PCB1 ROI sampling experiment; full-image inference remains unchanged."""
import csv
import hashlib
import json
import random
import time

import numpy as np
import torch
from PIL import Image
from anomalib.models import Patchcore
from controlled_common import ROOT, OUT, DEVICE, SPLITS_PATH, VISA_ROOT, preprocess
from inspect_regional_patches import get_region, get_patch_grid

SEED = 42
BANK = 2048
DEST = OUT / 'regional_exploratory/models/pcb1'


def reset_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if DEVICE == 'cuda':
        torch.cuda.manual_seed_all(SEED)


def main():
    reset_seed()
    if DEVICE == 'cuda':
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.reset_peak_memory_stats()
    generator = torch.Generator(device='cpu').manual_seed(SEED)
    with SPLITS_PATH.open(encoding='utf-8-sig', newline='') as f:
        rows = sorted(r['image'] for r in csv.DictReader(f)
                      if r['object']=='pcb1' and r['split']=='train' and r['label']=='normal')
    assert len(rows)==len(set(rows))==723
    model = Patchcore(backbone='wide_resnet50_2', layers=['layer2','layer3'],
                      pre_trained=True, coreset_sampling_ratio=.1, num_neighbors=9,
                      pre_processor=False, post_processor=False, evaluator=False,
                      visualizer=False).to(DEVICE).eval()
    candidates, counts = [], []
    digest = hashlib.sha256()
    start = time.perf_counter()
    with torch.inference_mode():
        for i, rel in enumerate(rows):
            with Image.open(VISA_ROOT / rel) as source:
                image = source.convert('RGB')
            grid = get_patch_grid(get_region(np.asarray(image)))
            assert grid.shape == (32,32)
            # Same full-grid random permutation as baseline; retain ROI entries.
            perm = torch.randperm(1024, generator=generator)
            valid = perm[torch.from_numpy(grid.ravel())[perm]]
            assert len(valid)>=64, rel
            idx = valid[:64]
            digest.update(idx.numpy().tobytes())
            x = preprocess(image,256)
            e = model.model.generate_embedding(model.model.feature_extractor(x))
            assert tuple(e.shape)==(1,1536,32,32)
            e = e.permute(0,2,3,1).reshape(-1,1536)
            candidates.append(e[idx.to(DEVICE)].cpu())
            counts.append(len(valid))
            if (i+1)%100==0 or i+1==len(rows):
                print(f'pcb1/regional: {i+1}/{len(rows)}',flush=True)
    pool = torch.cat(candidates).to(DEVICE)
    assert tuple(pool.shape)==(46272,1536)
    reset_seed()
    model.model.embedding_store = [pool]
    model.model.subsample_embedding(sampling_ratio=BANK/len(pool))
    bank = model.model.memory_bank.detach().cpu()
    assert tuple(bank.shape)==(BANK,1536) and torch.isfinite(bank).all()
    if DEVICE=='cuda':
        torch.cuda.synchronize()
    metrics = dict(category='pcb1',model='regional',seed=SEED,image_size=256,
                   interpolation='bilinear',batch_size=1,training_images=len(rows),
                   candidate_patches=len(pool),memory_bank_size=len(bank),embedding_dimension=1536,
                   original_patches_per_image=64,augmented_patches_per_image=0,
                   selection='roi_filtered_full_grid_permutation',roi_coverage_threshold=.25,
                   roi_code_sha256=hashlib.sha256((ROOT/'src/inspect_regional_patches.py').read_bytes()).hexdigest(),
                   min_roi_candidates=min(counts),max_roi_candidates=max(counts),
                   mean_roi_candidates=float(np.mean(counts)),
                   patch_indices_sha256=digest.hexdigest(),
                   training_manifest_sha256=hashlib.sha256('\n'.join(rows).encode()).hexdigest(),
                   training_time_seconds=round(time.perf_counter()-start,2),
                   peak_gpu_memory_mb=round(torch.cuda.max_memory_allocated()/1024**2,2) if DEVICE=='cuda' else 0,
                   device=DEVICE)
    DEST.mkdir(parents=True,exist_ok=True)
    path=DEST/'regional_memory_bank.pt'
    torch.save(dict(memory_bank=bank,backbone='wide_resnet50_2',layers=['layer2','layer3'],**metrics),path)
    metrics['checkpoint_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    (DEST/'regional_training_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps(metrics,indent=2))
    print('REGIONAL TRAINING: PASS')

if __name__=='__main__':
    main()

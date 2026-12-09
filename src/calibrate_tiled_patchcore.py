import csv
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
import inspect_tiled_images as tiling
from controlled_common import (OUT, SPLITS_PATH, ModelConfig, load_model,
                               load_validation_samples, preprocess)

BASE = OUT / 'tiled_exploratory'
DEST = BASE / 'calibration'
COUNTS = {'capsules': 433, 'pcb1': 723}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_tiled(category):
    folder = BASE / 'models' / category
    path = folder / 'tiled_memory_bank.pt'
    meta = json.loads((folder / 'tiled_training_metrics.json').read_text(encoding='utf-8'))
    assert sha(path) == meta['checkpoint_sha256']
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    for key, value in meta.items():
        if key != 'checkpoint_sha256':
            assert checkpoint[key] == value, key
    assert checkpoint['tile_code_sha256'] == sha(Path(tiling.__file__))
    assert checkpoint['overlap'] == tiling.OVERLAP == .25
    assert checkpoint['tile_count'] == 4 and checkpoint['patches_per_tile'] == 16
    with SPLITS_PATH.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    paths = sorted(r['image'] for r in rows if r['object'] == category and r['split'] == 'train' and r['label'] == 'normal')
    assert len(paths) == len(set(paths)) == COUNTS[category]
    assert not set(paths) & {s['filename'] for s in load_validation_samples(category)}
    digest = hashlib.sha256('\n'.join(paths).encode()).hexdigest()
    assert digest == checkpoint['training_manifest_sha256']
    baseline = torch.load(OUT / 'models' / category / 'baseline_memory_bank.pt', map_location='cpu', weights_only=True)
    assert baseline['training_manifest_sha256'] == digest
    assert not torch.equal(baseline['memory_bank'], checkpoint['memory_bank'])
    assert checkpoint['candidate_patches'] == len(paths)*64
    config = ModelConfig(category, 'tiled', 42, 256, path)
    return load_model(config), meta


def predict_tiled(model, path):
    with Image.open(path) as source:
        image = source.convert('RGB')
    boxes, tiles = tiling.extract_tiles(image)
    w, h = image.size
    merged = np.full((h,w), -np.inf, dtype=np.float32)
    scores = []
    with torch.inference_mode():
        for box, tile in zip(boxes, tiles):
            output = model.model(preprocess(tile, 256))
            score = float(output.pred_score.item())
            amap = output.anomaly_map.squeeze().detach().cpu().numpy().astype(np.float32)
            assert amap.ndim == 2 and np.isfinite(amap).all() and np.isfinite(score)
            x1,y1,x2,y2 = box
            resized = np.asarray(Image.fromarray(amap).resize((x2-x1,y2-y1), Image.Resampling.BILINEAR))
            region = merged[y1:y2,x1:x2]
            np.maximum(region, resized, out=region)
            scores.append(score)
    assert len(scores) == 4 and np.isfinite(merged).all()
    return max(scores), merged, scores


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    records, summaries = [], []
    for category in COUNTS:
        model, meta = load_tiled(category)
        samples = load_validation_samples(category)
        local = []
        for s in samples:
            score, amap, tiles = predict_tiled(model, s['image_path'])
            local.append(dict(model_id=f'{category}/tiled/seed42', category=category,
                              filename=s['filename'], anomaly_score=score,
                              **{f'tile_{i+1}_score':v for i,v in enumerate(tiles)}))
        values = np.array([r['anomaly_score'] for r in local])
        threshold = float(np.quantile(values,.95,method='linear'))
        for r in local:
            r.update(threshold=threshold, prediction=int(r['anomaly_score']>=threshold))
        records.extend(local)
        summary = dict(model_id=f'{category}/tiled/seed42', category=category, model='tiled', seed=42,
                       image_size=256, scoring='max_tile_pred_score', map_merge='pixelwise_max',
                       quantile=.95, threshold=threshold, normal_count=len(values),
                       false_positives=int((values>=threshold).sum()), fpr=float((values>=threshold).mean()),
                       min_score=float(values.min()), max_score=float(values.max()), mean_score=float(values.mean()),
                       checkpoint_sha256=meta['checkpoint_sha256'], tile_code_sha256=meta['tile_code_sha256'])
        summaries.append(summary)
        print(json.dumps(summary,indent=2),flush=True)
        del model
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    assert len(records)==290 and len(summaries)==2
    pd.DataFrame(records).to_csv(DEST/'validation_scores.csv',index=False)
    pd.DataFrame(summaries).to_csv(DEST/'calibrated_thresholds.csv',index=False)
    print('TILED CALIBRATION: PASS - 2 models, 290 normal predictions')

if __name__=='__main__':
    main()

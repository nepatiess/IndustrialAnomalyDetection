import json
import time
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import evaluate_cutpaste_patchcore as full
from train_regional_cutpaste_patchcore import (
    DEST as MODELS, CATEGORY, CONFIGURATIONS, POSITIONS,
    TILE_SIZE, STRIDE, SIZE, GRID_SIZE, DEVICE,
    load_image, tile_tensor, extract_features, sha256,
)

DEST = MODELS.parent / 'evaluation'


def load_model(configuration):
    folder = MODELS / CATEGORY / configuration
    checkpoint = torch.load(folder / 'memory_bank.pt', map_location='cpu', weights_only=True)
    for key, expected in dict(tile_size=TILE_SIZE, stride=STRIDE,
                              tiles_per_image=len(POSITIONS)).items():
        assert checkpoint[key] == expected, key
    # Reuse the already tested checkpoint validator without editing its file.
    previous = full.MODELS
    try:
        full.MODELS = MODELS
        return full.load_checkpoint(CATEGORY, configuration)
    finally:
        full.MODELS = previous


@torch.inference_mode()
def predict(model, bank, path, generators):
    image = load_image(path)
    merged = torch.full((SIZE, SIZE), -float('inf'), device=DEVICE)
    original = []
    for index, (x, y) in enumerate(POSITIONS):
        patches = extract_features(model, tile_tensor(image, index))
        score, raw = full.anomaly_scores(patches, bank)
        original.append(score)
        local = F.interpolate(raw, size=(TILE_SIZE, TILE_SIZE), mode='nearest')[0, 0]
        region = merged[y:y+TILE_SIZE, x:x+TILE_SIZE]
        region.copy_(torch.maximum(region, local))
    assert torch.isfinite(merged).all()
    raw = merged[None, None]
    maps = {sigma: (raw if sigma == 0 else generators[sigma](raw, image_size=(SIZE, SIZE)))
            for sigma in full.SIGMAS}
    raw_np = merged.cpu().numpy()
    maps_np = {sigma: value.cpu().numpy().squeeze() for sigma, value in maps.items()}
    assert all(value.shape == (SIZE, SIZE) for value in maps_np.values())
    scores = full.calculate_scores(float(torch.stack(original).max().item()), raw_np, maps_np)
    assert len(scores) == 22
    assert all(np.isfinite(float(v)) for v in scores.values())
    return scores


def main():
    print("REGIONAL EVALUATION STARTED", flush=True)
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(full.OUT / 'surface_severity_pilot/manifest.csv')
    partitions = json.loads((full.OUT / 'adaptive_scoring/partitions.json').read_text(encoding='utf-8'))
    samples = full.prepare_samples(CATEGORY, manifest, partitions)
    assert len(samples) == 93
    generators = {s: full.AnomalyMapGenerator(sigma=s).to(DEVICE).eval()
                  for s in full.SIGMAS if s != 0}
    reference = pd.read_csv(full.DEST / 'cutpaste_summary.csv')
    reference = reference[(reference.category == CATEGORY) & reference.configuration.isin(CONFIGURATIONS)]
    assert len(reference) == 44
    old_predictions = pd.read_csv(full.DEST / 'cutpaste_predictions.csv')
    records, summaries, timings = [], [], []
    for config in CONFIGURATIONS:
        print(f"Loading {config}...", flush=True)
        model, bank, digest = load_model(config)
        rows = []
        torch.cuda.synchronize()
        started = time.perf_counter()
        for i, sample in enumerate(samples, 1):
            scores = predict(model, bank, sample['path'], generators)
            for method, score in scores.items():
                rows.append(dict(model_id=f'{CATEGORY}/regional_{config}/seed42',
                    category=CATEGORY, configuration=config, checkpoint_sha256=digest,
                    group=sample['group'], source_image=sample['source_image'],
                    image=sample['path'].relative_to(full.ROOT).as_posix(),
                    label=sample['label'], kind=sample['kind'], severity=sample['severity'],
                    method=method, score=float(score)))
            if i % 10 == 0 or i == len(samples):
                print(f'{config}: {i}/{len(samples)}', flush=True)
        torch.cuda.synchronize()
        timings.append(dict(configuration=config, images=len(samples), seconds=time.perf_counter()-started))
        frame = pd.DataFrame(rows)
        keys = ['group','source_image','image','label','kind','severity','method']
        old = old_predictions[(old_predictions.category == CATEGORY) & (old_predictions.configuration == config)]
        matched = frame[keys].merge(old[keys], on=keys, validate='one_to_one')
        assert len(matched) == len(frame) == len(old)
        records.extend(rows)
        summaries.extend(full.summarize(rows))
        del model, bank
        gc.collect()
        torch.cuda.empty_cache()
    predictions = pd.DataFrame(records)
    results = pd.DataFrame(summaries)
    assert len(predictions) == 4092 and len(results) == 44
    metrics = full.METRICS
    comparison = results.merge(reference[['configuration','method',*metrics]], on=['configuration','method'], suffixes=('', '_full'), validate='one_to_one')
    for metric in metrics:
        comparison['delta_'+metric] = comparison[metric]-comparison[metric+'_full']
    control = results[results.configuration == 'imagenet_control']
    trained = results[results.configuration == 'cutpaste_v2']
    versus = trained.merge(control[['method',*metrics]], on='method', suffixes=('', '_control'), validate='one_to_one')
    for metric in metrics:
        versus['delta_'+metric] = versus[metric]-versus[metric+'_control']
    eligible = results[(results.normal_check_fpr <= .10) & (results.pilot_fpr == 0)].sort_values(['pilot_recall','pilot_auroc','normal_check_fpr'], ascending=[False,False,True])
    best = eligible.groupby('configuration').head(1)
    for name, frame in dict(regional_predictions=predictions, regional_summary=results, regional_vs_full=comparison, regional_vs_control=versus, eligible_methods=eligible, best_eligible_methods=best, timings=pd.DataFrame(timings)).items():
        frame.to_csv(DEST / (name+'.csv'), index=False)
    cols = ['configuration','method','pilot_auroc','pilot_recall','pilot_precision','pilot_f1','pilot_fpr','normal_check_fpr','paired_crossing']
    print('\nORIGINAL SCORES\n', results[results.method == 'original'][cols].to_string(index=False))
    print('\nBEST ELIGIBLE\n', best[cols].to_string(index=False))
    print('\nBEST AUROC\n', results.sort_values('pilot_auroc', ascending=False).groupby('configuration').head(1)[cols].to_string(index=False))
    audit = dict(models=2, image_inferences=186, tile_inferences=186*49, prediction_records=len(predictions), summary_records=len(results), eligible_methods=len(eligible), official_test_used=False, independent_validation=False, merge='pixelwise_max', original_score='max_tile_weighted_score', status='PASS')
    (DEST/'evaluation_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(audit, indent=2))
    print('REGIONAL EVALUATION: PASS')


if __name__ == '__main__':
    main()

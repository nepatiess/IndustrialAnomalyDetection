"""Capsules only: no pooling and layer4, matched normal training and pilot."""
import gc
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from anomalib.models.components import KCenterGreedy
import train_cutpaste_patchcore as t
import evaluate_cutpaste_patchcore as e

CATEGORY = 'capsules'
DEST = t.BASE / 'final_ablation'
CONFIGS = ('imagenet_control', 'cutpaste_v2')
VARIANTS = ('no_pooling', 'layer4')

@torch.inference_mode()
def features(model, tensor, variant):
    x = model.maxpool(model.relu(model.bn1(model.conv1(tensor))))
    x = model.layer1(x)
    a = model.layer2(x)
    b = model.layer3(a)
    if variant == 'layer4':
        c = F.avg_pool2d(model.layer4(b), 3, 1, 1)
        # Layer4 alone, native 8x8 grid; no artificial duplicate patches.
        z = c
    else:
        z = torch.cat((a, F.interpolate(b, size=a.shape[-2:], mode='nearest')), dim=1)
    return z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])

@torch.inference_mode()
def score(patches, bank, grid):
    d = torch.cdist(patches, bank)
    values, ids = d.min(1)
    idx = values.argmax()
    nearest = ids[idx]
    support_d = torch.cdist(bank[nearest].unsqueeze(0), bank).flatten()
    support_d[nearest] = float('inf')
    support = torch.cat((nearest.reshape(1), support_d.topk(8, largest=False).indices))
    w = 1 - torch.softmax(torch.cdist(patches[idx].unsqueeze(0), bank[support]).flatten(), 0)[0]
    return w * values[idx], values.reshape(1, 1, grid, grid)


def run(config, variant, samples, generators):
    t.reset_seed()
    model, source_hash, epochs = t.create_backbone(CATEGORY, config)
    images = t.training_images(CATEGORY)
    assert len(images) == 433
    grid, dim = (8, 512) if variant == 'layer4' else (32, 384)
    folder = DEST / 'models' / variant / config
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'memory_bank.pt'
    gen = torch.Generator().manual_seed(t.SEED)
    digest = hashlib.sha256()
    candidates = []
    started = time.perf_counter()
    print(f'\n{variant} / {config}: training', flush=True)
    for i, rel in enumerate(images, 1):
        idx = torch.randperm(grid**2, generator=gen)[:64]
        digest.update(idx.numpy().tobytes())
        if not path.exists():
            p = features(model, t.preprocess(t.DATASET / rel), variant)
            assert p.shape == (grid**2, dim)
            candidates.append(p[idx.to(p.device)].cpu())
        if i % 100 == 0 or i == len(images):
            print(f'Train {i}/{len(images)}', flush=True)
    meta = dict(category=CATEGORY, configuration=config, variant=variant, seed=t.SEED,
                grid=grid, dimension=dim, bank_size=t.BANK_SIZE, source_hash=source_hash,
                source_epochs=epochs, split_hash=t.sha256(t.SPLIT),
                manifest_hash=hashlib.sha256('\n'.join(images).encode()).hexdigest(),
                patch_hash=digest.hexdigest(), official_test_used=False)
    if path.exists():
        ck = torch.load(path, map_location='cpu', weights_only=True)
        assert ck['metadata'] == meta
        bank = ck['memory_bank']
    else:
        pool = torch.cat(candidates).to(t.DEVICE)
        assert pool.shape == (27712, dim) and torch.isfinite(pool).all()
        t.reset_seed()
        bank = KCenterGreedy(embedding=pool, sampling_ratio=t.BANK_SIZE/len(pool)).sample_coreset().detach().cpu().contiguous()
        del pool, candidates
        assert bank.shape == (t.BANK_SIZE, dim) and torch.isfinite(bank).all()
        tmp = path.with_suffix('.tmp')
        torch.save(dict(metadata=meta, memory_bank=bank), tmp)
        tmp.replace(path)
    assert bank.shape == (t.BANK_SIZE, dim) and torch.isfinite(bank).all()
    bank = bank.to(t.DEVICE)
    sha = t.sha256(path)
    torch.cuda.synchronize()
    train_seconds = time.perf_counter()-started
    started = time.perf_counter()
    rows = []
    print('Evaluation started', flush=True)
    for i, sample in enumerate(samples, 1):
        p = features(model, t.preprocess(sample['path']), variant)
        original, raw = score(p, bank, grid)
        maps = {s: (F.interpolate(raw, size=(t.SIZE,t.SIZE), mode='nearest') if s == 0 else generators[s](raw, image_size=(t.SIZE,t.SIZE))).detach().cpu().numpy().squeeze() for s in e.SIGMAS}
        scores = e.calculate_scores(float(original.item()), raw.detach().cpu().numpy().squeeze(), maps)
        assert len(scores) == 22
        for method, value in scores.items():
            assert np.isfinite(value)
            rows.append(dict(model_id=f'{CATEGORY}/{variant}_{config}/seed42', category=CATEGORY,
                configuration=config, checkpoint_sha256=sha, group=sample['group'],
                source_image=sample['source_image'], image=sample['path'].relative_to(t.ROOT).as_posix(),
                label=sample['label'], kind=sample['kind'], severity=sample['severity'], method=method, score=float(value)))
        if i % 25 == 0 or i == len(samples): print(f'Eval {i}/{len(samples)}', flush=True)
    summary = e.summarize(rows)
    for row in rows + summary: row['variant'] = variant
    torch.cuda.synchronize()
    timing = dict(variant=variant, configuration=config, bank_seconds=train_seconds, evaluation_seconds=time.perf_counter()-started, **{'checkpoint_sha256':sha})
    del model, bank
    gc.collect(); torch.cuda.empty_cache()
    print('MODEL: PASS', flush=True)
    return rows, summary, timing


def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(e.OUT / 'surface_severity_pilot/manifest.csv')
    partitions = json.loads((e.OUT / 'adaptive_scoring/partitions.json').read_text(encoding='utf-8'))
    samples = e.prepare_samples(CATEGORY, manifest, partitions)
    assert len(samples) == 93
    generators = {s:e.AnomalyMapGenerator(sigma=s).to(t.DEVICE).eval() for s in e.SIGMAS if s != 0}
    rows, summaries, timings = [], [], []
    for variant in VARIANTS:
        for config in CONFIGS:
            r, s, tm = run(config, variant, samples, generators)
            rows.extend(r); summaries.extend(s); timings.append(tm)
    pred, result = pd.DataFrame(rows), pd.DataFrame(summaries)
    assert len(pred) == 8184 and len(result) == 88
    assert not pred.duplicated(['model_id','group','image','method']).any()
    old = pd.read_csv(t.BASE / 'patchcore/evaluation/cutpaste_summary.csv')
    old = old[(old.category == CATEGORY) & old.configuration.isin(CONFIGS)]
    comparison = result.merge(old[['configuration','method',*e.METRICS]], on=['configuration','method'], suffixes=('','_pooled'), validate='many_to_one')
    assert len(comparison) == 88
    for m in e.METRICS: comparison['delta_'+m] = comparison[m]-comparison[m+'_pooled']
    eligible = result[(result.normal_check_fpr <= .1) & (result.pilot_fpr == 0)].sort_values(['pilot_recall','pilot_auroc'], ascending=False)
    for name, frame in [('predictions',pred),('summary',result),('vs_pooled',comparison),('eligible',eligible),('timings',pd.DataFrame(timings))]:
        frame.to_csv(DEST / (name+'.csv'), index=False)
    cols = ['variant','configuration','method','pilot_auroc','pilot_recall','pilot_precision','pilot_f1','pilot_fpr','normal_check_fpr','paired_crossing']
    print('\nORIGINAL SCORES\n', result[result.method=='original'][cols].to_string(index=False))
    print('\nBEST ELIGIBLE\n', eligible.groupby(['variant','configuration']).head(1)[cols].to_string(index=False))
    print('\nBEST AUROC\n', result.sort_values('pilot_auroc',ascending=False).groupby(['variant','configuration']).head(1)[cols].to_string(index=False))
    audit = dict(models=4, image_inferences=372, prediction_records=len(pred), summary_records=len(result), eligible_methods=len(eligible), official_test_used=False, independent_validation=False, status='PASS')
    (DEST/'evaluation_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2)); print('FINAL CUTPASTE ABLATION: PASS')

if __name__ == '__main__':
    main()

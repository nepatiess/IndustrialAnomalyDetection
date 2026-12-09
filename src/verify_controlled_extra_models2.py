from pathlib import Path
import csv
import json
import hashlib
import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/controlled_experiment'
records = {}
for category, count in [('capsules', 433), ('pcb1', 723)]:
    configs = {
        'baseline': (BASE/'models'/category, 256, 64, 2048),
        'bank8192': (BASE/'extra_models/bank8192'/category, 256, 64, 8192),
        'resolution384': (BASE/'extra_models/resolution384'/category, 384, 64, 2048),
        'resolution384_patch256': (BASE/'extra_models/resolution384_patch256'/category, 384, 256, 2048),
    }
    with (ROOT/'configs/splits/visa_splits_seed42.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = sorted(r['image'] for r in csv.DictReader(f) if r['object']==category and r['split']=='train' and r['label']=='normal')
    assert len(rows)==len(set(rows))==count, category
    manifest_hash = hashlib.sha256('\n'.join(rows).encode()).hexdigest()
    group = {}
    for name, (folder, size, patches, bank_size) in configs.items():
        tag = f'{category}/{name}'
        metrics = json.loads((folder/'baseline_training_metrics.json').read_text(encoding='utf-8-sig'))
        checkpoint = torch.load(folder/'baseline_memory_bank.pt', map_location='cpu', weights_only=True)
        assert all(k in checkpoint and checkpoint[k]==v for k,v in metrics.items()), tag
        expected = dict(category=category, model='baseline', seed=42, image_size=size, interpolation='bilinear', batch_size=1, training_images=count, candidate_patches=count*patches, memory_bank_size=bank_size, embedding_dimension=1536, original_patches_per_image=patches, augmented_patches_per_image=0, training_manifest_sha256=manifest_hash)
        assert all(metrics[k]==v for k,v in expected.items()), tag
        assert checkpoint['backbone']=='wide_resnet50_2' and checkpoint['layers']==['layer2','layer3'], tag
        bank = checkpoint['memory_bank']
        assert bank.shape==(bank_size,1536) and bank.dtype==torch.float32 and torch.isfinite(bank).all().item(), tag
        group[name] = dict(metrics, tensor_sha256=hashlib.sha256(bank.contiguous().numpy().tobytes()).hexdigest())
        print(tag, tuple(bank.shape), 'PASS')
    assert group['baseline']['patch_indices_sha256']==group['bank8192']['patch_indices_sha256'], category
    assert len({group[n]['patch_indices_sha256'] for n in ('baseline','resolution384','resolution384_patch256')})==3, category
    assert len({m['tensor_sha256'] for m in group.values()})==4, category
    records[category] = group
    print(category, 'CONTROLLED COMPARISON: PASS')
out = BASE/'audit/extra_models_verification_all.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({'passed':True,'model_count':8,'categories':records},indent=2),encoding='utf-8')
print('EXTRA MODEL AUDIT: PASS - 8 models')
print(out)

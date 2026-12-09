from pathlib import Path
import json
import hashlib
import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/controlled_experiment'
counts = {'candle': 720, 'capsules': 433, 'pcb1': 723}
records = []
for category, count in counts.items():
    manifests, patch_hashes, banks = set(), set(), set()
    for seed in (42, 123, 2026):
        folder = BASE / ('models' if seed == 42 else f'seed_stability/seed{seed}') / category
        pair = []
        for mode in ('baseline', 'lighting'):
            p = folder / f'{mode}_training_metrics.json'
            m = json.loads(p.read_text(encoding='utf-8'))
            c = torch.load(folder / f'{mode}_memory_bank.pt', map_location='cpu', weights_only=True)
            assert all(k in c and c[k] == v for k, v in m.items()), p
            expected = dict(category=category, model=mode, seed=seed, image_size=256, interpolation='bilinear', batch_size=1, training_images=count, candidate_patches=count*64, memory_bank_size=2048, embedding_dimension=1536, original_patches_per_image=64 if mode=='baseline' else 32, augmented_patches_per_image=0 if mode=='baseline' else 32)
            assert all(m[k] == v for k,v in expected.items()), p
            b = c['memory_bank']
            assert b.shape == (2048,1536) and b.dtype == torch.float32 and torch.isfinite(b).all().item(), p
            digest = hashlib.sha256(b.contiguous().numpy().tobytes()).hexdigest()
            banks.add(digest)
            manifests.add(m['training_manifest_sha256'])
            pair.append(m['patch_indices_sha256'])
            records.append({**m, 'memory_bank_sha256':digest, 'status':'PASS'})
            print(category, seed, mode, 'PASS')
        assert pair[0] == pair[1], (category,seed)
        patch_hashes.add(pair[0])
    assert len(manifests)==1 and len(patch_hashes)==3 and len(banks)==6, category
    print(category, 'PAIRED SEED AUDIT: PASS')
assert len(records)==18
out=BASE/'audit/seed_verification.json'
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps({'passed':True,'model_count':len(records),'records':records},indent=2),encoding='utf-8')
print('SEED AUDIT: PASS — 18 models')
print(out)

import csv
import hashlib
import json
import time
import torch
from torch.utils.data import DataLoader
from anomalib.models import EfficientAd
from lightning.pytorch import seed_everything
from train_efficientad import CategoryDataset, ROOT, OUT, sha


def main():
    seed_everything(42, workers=True)
    category = 'capsules'
    source = OUT / category / 'resume.pt'
    out = OUT.parent / 'checkpoint_10000' / category
    out.mkdir(parents=True, exist_ok=True)
    final = out / 'efficientad_model.pt'
    assert not final.exists(), 'Final model already exists'
    source_hash = sha(source)
    ck = torch.load(source, map_location='cpu', weights_only=True)
    train = CategoryDataset(category, 'train')
    val = CategoryDataset(category, 'val')
    manifest = hashlib.sha256('\n'.join(train.paths).encode()).hexdigest()
    assert ck['category'] == category and ck['manifest'] == manifest
    assert ck['step'] == 10000 and ck['target_steps'] == 70000
    records = ck['records']
    assert len(records) == ck['step']
    assert [r['step'] for r in records] == list(range(1, ck['step'] + 1))
    with (ROOT / 'configs/splits/visa_splits_seed42.csv').open(encoding='utf-8-sig') as f:
        test = {r['image'] for r in csv.DictReader(f) if r['object'] == category and r['split'] == 'test'}
    assert not set(train.paths) & set(val.paths)
    assert not (set(train.paths) | set(val.paths)) & test
    print('CHECKPOINT VERIFIED:', ck['step'], flush=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = EfficientAd(model_size='small', pre_processor=False, post_processor=False, evaluator=False, visualizer=False).model
    net.load_state_dict(ck['state_dict'], strict=True)
    net.to(device).eval().requires_grad_(False)
    for name, tensor in net.state_dict().items():
        assert torch.isfinite(tensor).all(), name
    assert (net.mean_std['std'] > 0).all()
    start = time.perf_counter()
    with torch.no_grad():        
        st, ae = [], []
        for i, x in enumerate(DataLoader(val, batch_size=1, num_workers=0), 1):
            a, b = net.get_maps(x.to(device), normalize=False)
            st.append(a.flatten().cpu()); ae.append(b.flatten().cpu())
            if i % 20 == 0 or i == len(val):
                print(f'Map normalization: {i}/{len(val)}', flush=True)
        quantiles = {}
        for name, maps in [('st', st), ('ae', ae)]:
            q = torch.quantile(torch.cat(maps), torch.tensor([.9, .995]))
            assert torch.isfinite(q).all() and q[1] > q[0]
            quantiles['qa_' + name] = q[0].to(device)
            quantiles['qb_' + name] = q[1].to(device)
        net.quantiles.update(quantiles)
        scores = []
        for path, x in zip(val.paths, DataLoader(val, batch_size=1, num_workers=0), strict=True):
            p = net(x.to(device))
            assert torch.isfinite(p.pred_score).all() and torch.isfinite(p.anomaly_map).all()
            assert tuple(p.anomaly_map.shape) == (1, 1, 256, 256)
            scores.append({'image': path, 'score': p.pred_score.item()})
    threshold = torch.quantile(torch.tensor([r['score'] for r in scores], dtype=torch.float64), .95).item()
    for r in scores:
        r['predicted_anomaly'] = int(r['score'] >= threshold)
    tmp = final.with_suffix('.tmp')
    torch.save({'state_dict': {k:v.cpu() for k,v in net.state_dict().items()}, 'category':category, 'model':'efficientad', 'steps':ck['step'], 'model_size':'small', 'seed':42, 'image_size':256, 'training_manifest_sha256':manifest}, tmp)
    net.load_state_dict(torch.load(tmp, map_location='cpu', weights_only=True)['state_dict'], strict=True)
    assert sha(source) == source_hash
    tmp.replace(final)
    for filename, rows in [('loss.csv', records), ('validation_scores.csv', scores)]:
        with (out / filename).open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    metrics = {'category':category, 'steps':ck['step'], 'original_target_steps':ck['target_steps'], 'training_images':len(train), 'validation_images':len(val), 'training_seconds':ck['seconds'], 'peak_gpu_mib':ck['peak'], 'final_loss':records[-1]['loss'], 'threshold':threshold, 'quantile':.95, 'validation_false_positives':sum(r['predicted_anomaly'] for r in scores), 'validation_fpr':sum(r['predicted_anomaly'] for r in scores)/len(scores), 'finalization_seconds':time.perf_counter()-start, 'source_checkpoint_sha256':source_hash, 'checkpoint_sha256':sha(final), 'training_manifest_sha256':manifest, 'device':device}
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2)); print('EFFICIENTAD CHECKPOINT FINALIZATION: PASS')

if __name__ == '__main__':
    main()

from pathlib import Path
import csv
import hashlib
import json
import gc
import torch
from evaluate_padim_test import load_padim
from evaluate_multicategory_test import predict

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {'candle': 720, 'capsules': 433, 'pcb1': 723}

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    with (ROOT/'configs/splits/visa_splits_seed42.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    results = []
    for category, expected in COUNTS.items():
        sources = [ROOT/'datasets/VisA'/r['image'] for r in rows if r['object']==category and r['split']=='train' and r['label']=='normal']
        prepared = ROOT/'datasets/prepared'/category/'train/good'
        assert len(sources)==expected and len({p.name for p in sources})==expected
        assert {p.name for p in prepared.glob('*.JPG')} == {p.name for p in sources}, category
        for source in sources:
            assert digest(source)==digest(prepared/source.name), str(source)
        print(f'{category}: {expected}/{expected} training files SHA-256 PASS', flush=True)
        folder = ROOT/'results/models/padim'/category
        path = folder/'padim_model.pt'
        metrics = json.loads((folder/'training_metrics.json').read_text(encoding='utf-8-sig'))
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        assert metrics['category']==checkpoint['category']==category
        assert metrics['training_images']==expected
        assert metrics['image_size']==checkpoint['image_size']==256
        assert metrics['n_features']==checkpoint['n_features']==100
        assert checkpoint['backbone']=='resnet18' and checkpoint['layers']==['layer1','layer2','layer3']
        state = checkpoint['state_dict']
        assert state and all(torch.isfinite(t).all().item() for t in state.values() if torch.is_tensor(t) and t.is_floating_point())
        del state, checkpoint
        model = load_padim(category)
        val = next(r for r in rows if r['object']==category and r['split']=='val' and r['label']=='normal')
        score, anomaly_map = predict(model, ROOT/'datasets/VisA'/val['image'])
        import numpy as np
        assert np.isfinite(score) and np.isfinite(anomaly_map).all() and anomaly_map.shape==(256,256)
        results.append(dict(category=category, training_files=expected, content_match=True, checkpoint_sha256=digest(path), checkpoint_bytes=path.stat().st_size, strict_load=True, finite_state=True, smoke_score=score, map_shape=list(anomaly_map.shape), passed=True))
        del model
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        print(f'{category}: checkpoint and inference PASS', flush=True)
    out = ROOT/'results/controlled_experiment/audit/padim_verification.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(passed=True, training_files=sum(COUNTS.values()), models=results), indent=2), encoding='utf-8')
    print('PADIM AUDIT: PASS - 3 models, 1876 training files')
    print(out)

if __name__=='__main__':
    main()

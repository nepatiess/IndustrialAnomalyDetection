import gc
import hashlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from controlled_common import ROOT, OUT, VISA_ROOT, load_validation_samples, load_mask
import json
from anomalib.models import EfficientAd
from torchvision.transforms import v2
from train_efficientad import CategoryDataset
BASE = OUT / 'efficientad_exploratory/checkpoint_10000'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
def load_efficient(category):
    folder = BASE / category
    meta = json.loads((folder/'metrics.json').read_text())
    path = folder/'efficientad_model.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['checkpoint_sha256']
    ck = torch.load(path, map_location='cpu', weights_only=True)
    assert ck['category'] == category and ck['steps'] == meta['steps'] == 10000
    assert ck['training_manifest_sha256'] == meta['training_manifest_sha256'] == hashlib.sha256('\n'.join(CategoryDataset(category,'train').paths).encode()).hexdigest()
    net = EfficientAd(model_size='small', pre_processor=False, post_processor=False, evaluator=False, visualizer=False).model
    net.load_state_dict(ck['state_dict'], strict=True)
    return net.to(DEVICE).eval().requires_grad_(False), meta

transform = v2.Compose([v2.Resize((256,256),antialias=True),v2.ToImage(),v2.ToDtype(torch.float32,scale=True)])
@torch.no_grad()
def predict_efficient(model,path):
    with Image.open(path) as im:
        x = transform(im.convert('RGB')).unsqueeze(0).to(DEVICE)
    p = model(x)
    score = p.pred_score.item(); amap = p.anomaly_map.squeeze().cpu().numpy()
    assert amap.shape == (256,256) and np.isfinite(amap).all() and np.isfinite(score)
    return score, amap, None

DEST = BASE / 'surface_severity_evaluation'
KINDS = ('scratch', 'spot', 'color_shift')
SEVERITIES = ('mild', 'medium', 'strong')

def main():
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(OUT/'surface_severity_pilot/manifest.csv')
    tiled = pd.read_csv(OUT/'tiled_exploratory/surface_severity_evaluation/severity_summary.csv')
    old = pd.read_csv(OUT/'surface_severity_evaluation/severity_summary.csv')
    records, summaries = [], []
    for category in ('capsules',):
        mid = f'{category}/efficientad10000/seed42'
        model, meta = load_efficient(category)
        threshold = float(meta['threshold'])
        subset = manifest[manifest.category == category]
        assert len(subset)==36 and subset.source_image.nunique()==4
        assert not subset.duplicated(['source_image','kind','severity']).any()
        valid = {s['filename'] for s in load_validation_samples(category)}
        assert set(subset.source_image)<=valid
        local, pixels = [], []
        for source, group in subset.groupby('source_image'):
            path = VISA_ROOT/source
            assert set(group.source_sha256)=={hashlib.sha256(path.read_bytes()).hexdigest()}
            for _, g in group.groupby('kind'):
                assert set(g.severity)==set(SEVERITIES) and g.placement_sha256.nunique()==1
            original_score, original_map, _ = predict_efficient(model,path)
            samples = [('normal','normal',path,None,0,original_score,original_map)]
            for r in group.itertuples():
                score, amap, _ = predict_efficient(model,ROOT/r.image)
                assert amap.shape==original_map.shape
                samples.append((r.kind,r.severity,ROOT/r.image,ROOT/r.mask,1,score,amap))
            for kind,severity,image,mask_path,label,score,amap in samples:
                small = np.asarray(Image.fromarray(amap).resize((256,256),Image.Resampling.BILINEAR))
                mask = load_mask(mask_path,(256,256))
                assert not label or mask.any()
                pixels.append((kind,severity,mask.ravel(),small.ravel()))
                local.append(dict(model_id=mid,category=category,model='efficientad10000',seed=42,source_image=source,image=str(image.relative_to(ROOT)),kind=kind,severity=severity,label=label,anomaly_score=score,threshold=threshold,prediction=int(score>=threshold),score_delta=score-original_score,normal_to_anomaly=int(label==1 and original_score<threshold<=score)))
        df=pd.DataFrame(local)
        records.extend(local)
        for kind in ('all',*KINDS):
            for severity in ('all',*SEVERITIES):
                def selected(k,s):
                    return k=='normal' or ((kind=='all' or k==kind) and (severity=='all' or s==severity))
                g=df[[selected(k,s) for k,s in zip(df.kind,df.severity)]]
                pos=g[g.label==1]; neg=g[g.label==0]
                p=[(m,a) for k,s,m,a in pixels if selected(k,s)]
                summaries.append(dict(model_id=mid,category=category,model='efficientad10000',seed=42,kind=kind,severity=severity,normal_count=len(neg),anomaly_count=len(pos),image_auroc=roc_auc_score(g.label,g.anomaly_score),pixel_auroc=roc_auc_score(np.concatenate([x[0] for x in p]),np.concatenate([x[1] for x in p])),recall=pos.prediction.mean(),fpr=neg.prediction.mean(),mean_score_delta=pos.score_delta.mean(),paired_increase=(pos.score_delta>0).mean(),normal_to_anomaly_count=int(pos.normal_to_anomaly.sum())))
        print(mid,'PASS - 40 predictions',flush=True)
        del model
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    result=pd.DataFrame(summaries)
    assert len(records)==40 and len(result)==16
    pd.DataFrame(records).to_csv(DEST/'severity_predictions.csv',index=False)
    result.to_csv(DEST/'severity_summary.csv',index=False)
    comparison=pd.concat([old[(old.category.eq('capsules')) & (old.model=='baseline') & (old.seed==42)],tiled[tiled.category.eq('capsules')],result],ignore_index=True)
    comparison=comparison[(comparison.kind=='all') & (comparison.severity=='all')]
    comparison.to_csv(DEST/'baseline_comparison.csv',index=False)
    print(comparison[['model_id','image_auroc','pixel_auroc','recall','fpr','mean_score_delta']].to_string(index=False))
    print('EFFICIENTAD SEVERITY: PASS - 1 model, 40 predictions, 16 summaries')

if __name__=='__main__':
    main()

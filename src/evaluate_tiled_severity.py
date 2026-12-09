import gc
import hashlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from controlled_common import ROOT, OUT, VISA_ROOT, load_validation_samples, load_mask
from calibrate_tiled_patchcore import BASE, load_tiled, predict_tiled

DEST = BASE / 'surface_severity_evaluation'
KINDS = ('scratch', 'spot', 'color_shift')
SEVERITIES = ('mild', 'medium', 'strong')

def main():
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(OUT/'surface_severity_pilot/manifest.csv')
    cal = pd.read_csv(BASE/'calibration/calibrated_thresholds.csv').set_index('model_id')
    old = pd.read_csv(OUT/'surface_severity_evaluation/severity_summary.csv')
    records, summaries = [], []
    for category in ('capsules','pcb1'):
        mid = f'{category}/tiled/seed42'
        model, meta = load_tiled(category)
        assert meta['checkpoint_sha256'] == cal.loc[mid,'checkpoint_sha256']
        threshold = float(cal.loc[mid,'threshold'])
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
            original_score, original_map, _ = predict_tiled(model,path)
            samples = [('normal','normal',path,None,0,original_score,original_map)]
            for r in group.itertuples():
                score, amap, _ = predict_tiled(model,ROOT/r.image)
                assert amap.shape==original_map.shape
                samples.append((r.kind,r.severity,ROOT/r.image,ROOT/r.mask,1,score,amap))
            for kind,severity,image,mask_path,label,score,amap in samples:
                small = np.asarray(Image.fromarray(amap).resize((256,256),Image.Resampling.BILINEAR))
                mask = load_mask(mask_path,(256,256))
                assert not label or mask.any()
                pixels.append((kind,severity,mask.ravel(),small.ravel()))
                local.append(dict(model_id=mid,category=category,model='tiled',seed=42,source_image=source,image=str(image.relative_to(ROOT)),kind=kind,severity=severity,label=label,anomaly_score=score,threshold=threshold,prediction=int(score>=threshold),score_delta=score-original_score,normal_to_anomaly=int(label==1 and original_score<threshold<=score)))
        df=pd.DataFrame(local)
        records.extend(local)
        for kind in ('all',*KINDS):
            for severity in ('all',*SEVERITIES):
                def selected(k,s):
                    return k=='normal' or ((kind=='all' or k==kind) and (severity=='all' or s==severity))
                g=df[[selected(k,s) for k,s in zip(df.kind,df.severity)]]
                pos=g[g.label==1]; neg=g[g.label==0]
                p=[(m,a) for k,s,m,a in pixels if selected(k,s)]
                summaries.append(dict(model_id=mid,category=category,model='tiled',seed=42,kind=kind,severity=severity,normal_count=len(neg),anomaly_count=len(pos),image_auroc=roc_auc_score(g.label,g.anomaly_score),pixel_auroc=roc_auc_score(np.concatenate([x[0] for x in p]),np.concatenate([x[1] for x in p])),recall=pos.prediction.mean(),fpr=neg.prediction.mean(),mean_score_delta=pos.score_delta.mean(),paired_increase=(pos.score_delta>0).mean(),normal_to_anomaly_count=int(pos.normal_to_anomaly.sum())))
        print(mid,'PASS - 40 predictions',flush=True)
        del model
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    result=pd.DataFrame(summaries)
    assert len(records)==80 and len(result)==32
    pd.DataFrame(records).to_csv(DEST/'severity_predictions.csv',index=False)
    result.to_csv(DEST/'severity_summary.csv',index=False)
    comparison=pd.concat([old[(old.category.isin(['capsules','pcb1'])) & (old.model=='baseline') & (old.seed==42)],result],ignore_index=True)
    comparison=comparison[(comparison.kind=='all') & (comparison.severity=='all')]
    comparison.to_csv(DEST/'baseline_comparison.csv',index=False)
    print(comparison[['model_id','image_auroc','pixel_auroc','recall','fpr','mean_score_delta']].to_string(index=False))
    print('TILED SEVERITY: PASS - 2 models, 80 predictions, 32 summaries')

if __name__=='__main__':
    main()

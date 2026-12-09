import gc
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter, label
from sklearn.metrics import roc_auc_score, average_precision_score
from controlled_common import ROOT, OUT, VISA_ROOT, get_all_model_configs, load_model, predict, load_validation_samples

DEST = OUT / 'adaptive_scoring'
SEED = 42

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def top(a, fraction):
    a = a.ravel()
    k = max(1, int(np.ceil(a.size * fraction)))
    return float(np.partition(a, a.size-k)[-k:].mean())

def scores(original, a, center, scale):
    z = (a-center)/scale
    local = a-gaussian_filter(a, sigma=max(1, min(a.shape)/32))
    labels, n = label(z > 3)
    mass = np.bincount(labels.ravel(), weights=np.maximum(z-3,0).ravel(), minlength=n+1)
    return dict(original=original, max=float(a.max()), top001=top(a,.001), top005=top(a,.005), top01=top(a,.01), top05=top(a,.05), local_contrast=top(local,.005), spatial_max=float(z.max()), spatial_top005=top(z,.005), spatial_top01=top(z,.01), connected_component=float(mass[1:].max()/a.size) if n else 0.)

def main():
    DEST.mkdir(parents=True, exist_ok=True)
    manifest=pd.read_csv(OUT/'surface_severity_pilot/manifest.csv')
    assert len(manifest)==108
    assert not manifest.duplicated(['category','source_image','kind','severity']).any()
    calibration=pd.concat([pd.read_csv(OUT/p) for p in ['calibration/calibrated_thresholds.csv','pcb1_exploratory/calibration/calibrated_thresholds.csv','regional_exploratory/calibration/calibrated_thresholds.csv']]).set_index('model_id',verify_integrity=True)
    configs=get_all_model_configs()
    assert len(configs)==31 and set(calibration.index)=={c.model_id for c in configs}
    partitions={}
    for category in sorted(manifest.category.unique()):
        subset=manifest[manifest.category==category]
        pilot=set(subset.source_image)
        val={s['filename']:s['image_path'] for s in load_validation_samples(category)}
        assert len(pilot)==4 and len(subset)==36 and pilot<=set(val)
        for r in subset.itertuples():
            assert sha(val[r.source_image])==r.source_sha256
            assert (ROOT/r.image).is_file()
        for _,g in subset.groupby(['source_image','kind']):
            assert set(g.severity)=={'mild','medium','strong'} and g.placement_sha256.nunique()==1
        names=np.random.default_rng(SEED).permutation(sorted(set(val)-pilot)).tolist()
        # Separate fitting, calibration and untouched normal diagnostic groups.
        n=len(names); a=n//2; b=a+(n-a)//2
        partitions[category]={'fit':names[:a],'calibration':names[a:b],'normal_check':names[b:],'pilot':sorted(pilot)}
    (DEST/'partitions.json').write_text(json.dumps(partitions,indent=2),encoding='utf-8')
    rows=[]; summaries=[]; thresholds=[]
    for c in configs:
        assert sha(c.checkpoint)==calibration.loc[c.model_id,'checkpoint_sha256']
        model=load_model(c); p=partitions[c.category]
        def infer(path):
            s,m=predict(model,path,c.image_size)
            return s,m.astype(np.float32)
        maps=np.stack([infer(VISA_ROOT/name)[1] for name in p['fit']])
        center=np.median(maps,axis=0)
        mad=1.4826*np.median(np.abs(maps-center),axis=0)
        scale=np.maximum(mad,max(float(np.median(mad))*.25,1e-6))
        del maps,mad
        np.savez_compressed(DEST/(c.model_id.replace('/','_')+'_spatial.npz'),center=center,scale=scale)
        samples=[]
        for group in ['calibration','normal_check','pilot']:
            for name in p[group]:
                samples.append((group,name,VISA_ROOT/name,0,'normal','normal'))
        for r in manifest[manifest.category==c.category].itertuples():
            samples.append(('pilot',r.source_image,ROOT/r.image,1,r.kind,r.severity))
        records=[]
        for group,source,path,y,kind,severity in samples:
            s,m=infer(path)
            assert m.shape==center.shape
            for method,value in scores(s,m,center,scale).items():
                assert np.isfinite(value)
                records.append(dict(model_id=c.model_id,category=c.category,method=method,group=group,source_image=source,image=path.relative_to(ROOT).as_posix(),label=y,kind=kind,severity=severity,score=value))
        df=pd.DataFrame(records)
        for method,g in df.groupby('method'):
            cal=g[g.group=='calibration']; check=g[g.group=='normal_check']; pilot=g[g.group=='pilot']; pos=pilot[pilot.label==1]; neg=pilot[pilot.label==0]
            for q in [.90,.95]:
                t=float(np.quantile(cal.score,q,method='higher'))
                # Strict > avoids classifying tied zero component scores as anomalies.
                thresholds.append(dict(model_id=c.model_id,method=method,quantile=q,threshold=t,comparison='>',checkpoint_sha256=calibration.loc[c.model_id,'checkpoint_sha256']))
                summaries.append(dict(model_id=c.model_id,category=c.category,method=method,quantile=q,threshold=t,fit_count=len(p['fit']),calibration_count=len(cal),normal_check_count=len(check),calibration_fpr=float((cal.score>t).mean()),normal_check_fpr=float((check.score>t).mean()),pilot_fpr=float((neg.score>t).mean()),pilot_recall=float((pos.score>t).mean()),pilot_auroc=roc_auc_score(pilot.label,pilot.score),pilot_ap=average_precision_score(pilot.label,pilot.score),paired_increase=float((pos.score.to_numpy()>pos.source_image.map(neg.set_index('source_image').score).to_numpy()).mean())))
        rows.extend(records)
        del model
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        print(c.model_id,'PASS',flush=True)
    result=pd.DataFrame(summaries)
    assert len(result)==31*11*2
    pd.DataFrame(rows).to_csv(DEST/'adaptive_scores.csv',index=False)
    pd.DataFrame(thresholds).to_csv(DEST/'adaptive_thresholds.csv',index=False)
    result.to_csv(DEST/'adaptive_summary.csv',index=False)
    print(result[result["quantile"]==.95].sort_values(['category','pilot_auroc'],ascending=[True,False]).groupby('category').head(8)[['model_id','method','pilot_auroc','pilot_recall','normal_check_fpr','paired_increase']].to_string(index=False))
    print('ADAPTIVE SCORING: PASS - 31 models, 11 methods, 682 summaries; no official test read')

if __name__=='__main__':
    main()

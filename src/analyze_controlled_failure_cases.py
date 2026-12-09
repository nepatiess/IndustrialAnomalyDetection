import gc, hashlib, json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from controlled_common import ROOT, OUT, COUNTS, get_model_configs, load_model, load_test_samples, load_mask, predict

folder = OUT / 'failure_analysis'
folder.mkdir(parents=True, exist_ok=True)
p = pd.read_csv(OUT/'test/controlled_test_predictions.csv')
p = p[(p.seed == 42) & p.model.isin(['baseline','lighting','padim'])].copy()
assert len(p)==1680 and not p.duplicated(['model_id','filename']).any()
assert (p.prediction == (p.anomaly_score >= p.threshold).astype(int)).all()
assert (p.result == np.select([(p.label==1)&(p.prediction==1),(p.label==1)&(p.prediction==0),(p.label==0)&(p.prediction==1)],['TP','FN','FP'],default='TN')).all()
cal = pd.read_csv(OUT/'calibration/calibrated_thresholds.csv').set_index('model_id')
assert cal.index.is_unique
cases=[]; details=[]; maps={}; samples={}
for category in COUNTS:
    manifest={s['filename']:s for s in load_test_samples(category)}
    samples.update(manifest)
    q=p[p.category==category]
    for model in ['baseline','lighting','padim']:
        r=q[q.model==model]
        assert set(r.filename)==set(manifest)
        assert all(manifest[x.filename]['label']==x.label for x in r.itertuples())
    for failure in ['FN','FP']:
        candidates=q[q.result==failure].groupby('filename').size().rename('error_count').reset_index().sort_values(['error_count','filename'],ascending=[False,True])
        assert len(candidates)>=4, (category,failure,len(candidates))
        for row in candidates.head(4).itertuples():
            cid=len(cases)+1
            cases.append(dict(case_id=cid,category=category,filename=row.filename,label=manifest[row.filename]['label'],failure_type=failure,error_count=int(row.error_count),visualization=f'results/controlled_experiment/failure_analysis/case_{cid:02d}.png',manual_observation='',possible_cause='',proposed_solution=''))
assert len({c['filename'] for c in cases})==24
for config in get_model_configs():
    if config.seed!=42 or config.model not in ['baseline','lighting','padim']: continue
    digest=hashlib.sha256(config.checkpoint.read_bytes()).hexdigest()
    threshold=float(cal.loc[config.model_id,'threshold'])
    assert digest==cal.loc[config.model_id,'checkpoint_sha256']
    model=load_model(config)
    for case in cases:
        if case['category']!=config.category: continue
        s=samples[case['filename']]; cid=case['case_id']
        row=p[(p.model_id==config.model_id)&(p.filename==case['filename'])].iloc[0]
        assert row.checkpoint_sha256==digest and np.isclose(row.threshold,threshold,rtol=0,atol=1e-9)
        score,amap=predict(model,s['image_path'],config.image_size)
        assert np.isclose(score,row.anomaly_score,rtol=1e-5,atol=1e-5) and int(score>=threshold)==row.prediction
        mask=load_mask(s['mask_path'],amap.shape)
        peak=np.unravel_index(amap.argmax(),amap.shape)
        maps[cid,config.model]=amap
        details.append(dict(case_id=cid,category=config.category,filename=case['filename'],model=config.model,label=case['label'],score=score,threshold=threshold,prediction=int(row.prediction),result=row.result,defect_area_ratio=float(mask.mean()),peak_inside_defect=bool(mask[peak]),checkpoint_sha256=digest))
    del model; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
d=pd.DataFrame(details)
assert len(d)==72 and not d.duplicated(['case_id','model']).any()
for case in cases:
    cid=case['case_id']; s=samples[case['filename']]; group=d[d.case_id==cid]
    assert (group.result==case['failure_type']).sum()==case['error_count']
    with Image.open(s['image_path']) as im: rgb=np.asarray(im.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
    mask=load_mask(s['mask_path'],(256,256))
    fig,axes=plt.subplots(1,5,figsize=(16,4))
    axes[0].imshow(rgb); axes[0].set_title('Original')
    axes[1].imshow(mask,cmap='gray',vmin=0,vmax=1); axes[1].set_title(f'GT mask: {mask.mean()*100:.3f}%')
    for ax,name in zip(axes[2:],['baseline','lighting','padim']):
        r=group[group.model==name].iloc[0]; amap=maps[cid,name]
        ax.imshow(rgb); ax.imshow(amap,cmap='jet',alpha=.5,extent=(0,256,256,0))
        if mask.any(): ax.contour(mask,levels=[.5],colors='white',linewidths=.7)
        ax.set_title(f'{name}: {r.result}\nScore {r.score:.3f} / {r.threshold:.3f}')
    for ax in axes: ax.axis('off')
    fig.suptitle(f'Case {cid:02d} | {case["filename"]} | {case["failure_type"]}'); fig.tight_layout()
    fig.savefig(ROOT/case['visualization'],dpi=150); plt.close(fig)
    print(f'Case {cid:02d}: {case["category"]} {case["failure_type"]} | {case["error_count"]}/3 errors')
pd.DataFrame(cases).to_csv(folder/'selected_cases.csv',index=False,encoding='utf-8-sig')
d.to_csv(folder/'model_failure_details.csv',index=False,encoding='utf-8-sig')
errors=int(d.result.isin(['FN','FP']).sum())
(folder/'failure_verification.json').write_text(json.dumps(dict(passed=True,case_count=24,prediction_count=72,error_count=errors,prediction_recheck_passed=True,official_test_manifest_match=True,fixed_calibrated_thresholds=True,manual_analysis_completed=False,selection='Four FN and four FP per category, ranked by number of failing models then filename; descriptive, not representative.'),indent=2),encoding='utf-8')
print(f'FAILURE ANALYSIS: PASS - 24 cases, 72 predictions, {errors} errors')

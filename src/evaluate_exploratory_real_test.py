import csv, gc
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from controlled_common import OUT, SPLITS_PATH, load_test_samples, load_mask
from evaluate_efficientad_severity import load_efficient, predict_efficient
from calibrate_tiled_patchcore import load_tiled, predict_tiled, BASE as TILED

DEST = OUT/'exploratory_real_test'

def main():
    cal = pd.read_csv(TILED/'calibration/calibrated_thresholds.csv', float_precision='round_trip').set_index('model_id')
    details, summaries = [], []
    for category, name in [('capsules','efficientad10000'),('capsules','tiled'),('pcb1','tiled')]:
        mid = f'{category}/{name}/seed42'
        if name == 'tiled':
            model, meta = load_tiled(category)
            assert meta['checkpoint_sha256'] == cal.loc[mid,'checkpoint_sha256']
            threshold = float(cal.loc[mid,'threshold'])
            predict = predict_tiled
        else:
            model, meta = load_efficient(category)
            threshold = float(meta['threshold'])
            predict = predict_efficient
        assert np.isfinite(threshold)
        samples = load_test_samples(category)
        assert len(samples) == {'capsules':160,'pcb1':200}[category]
        assert sum(s['label'] for s in samples)==100
        with SPLITS_PATH.open(encoding='utf-8-sig') as f:
            development = {r['image'] for r in csv.DictReader(f) if r['object']==category and r['split'] in ('train','val')}
        assert not development.intersection(s['filename'] for s in samples)
        local, maps, masks = [], [], []
        base = dict(model_id=mid,category=category,model=name,seed=42,image_size=256,threshold=threshold,checkpoint_sha256=meta['checkpoint_sha256'])
        for i,s in enumerate(samples,1):
            score, amap, _ = predict(model,s['image_path'])
            if amap.shape != (256,256):
                amap = np.asarray(Image.fromarray(amap.astype(np.float32)).resize((256,256),Image.Resampling.BILINEAR))
            mask = load_mask(s['mask_path'],(256,256))
            assert np.isfinite(score) and np.isfinite(amap).all() and (not s['label'] or mask.any())
            maps.append(amap.astype(np.float32).ravel()); masks.append(mask.astype(np.uint8).ravel())
            p=int(score>=threshold); y=s['label']
            local.append(dict(**base,filename=s['filename'],label=y,anomaly_score=score,prediction=p,result=('TP' if p else 'FN') if y else ('FP' if p else 'TN')))
            if i%40==0 or i==len(samples): print(f'{mid}: {i}/{len(samples)}',flush=True)
        df=pd.DataFrame(local); assert df.filename.is_unique
        y=df.label; a=df.anomaly_score; p=df.prediction
        tn,fp,fn,tp=map(int,confusion_matrix(y,p,labels=[0,1]).ravel())
        recall=tp/(tp+fn); fpr=fp/(fp+tn)
        summaries.append(dict(**base,sample_count=len(df),pixel_grid=256,image_auroc=roc_auc_score(y,a),average_precision=average_precision_score(y,a),pixel_auroc=roc_auc_score(np.concatenate(masks),np.concatenate(maps)),accuracy=(tp+tn)/len(df),precision=tp/(tp+fp) if tp+fp else 0.,recall=recall,f1=2*tp/(2*tp+fp+fn),balanced_accuracy=(recall+1-fpr)/2,fpr=fpr,tn=tn,fp=fp,fn=fn,tp=tp))
        details.extend(local)
        del model,maps,masks
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    assert len(details)==520 and len(summaries)==3
    DEST.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(details).to_csv(DEST/'test_predictions.csv',index=False)
    result=pd.DataFrame(summaries); result.to_csv(DEST/'test_summary.csv',index=False)
    print(result[['model_id','image_auroc','pixel_auroc','precision','recall','f1','fpr','tp','fp','fn','tn']].to_string(index=False))
    print('EXPLORATORY REAL TEST: PASS - 3 models, 520 predictions')

if __name__=='__main__': main()

import gc
import hashlib
import numpy as np
import pandas as pd
import torch
from controlled_common import OUT, ROOT, DEVICE, COUNTS, get_model_configs, load_model, load_validation_samples, predict


def main():
    configs=get_model_configs()
    for c in configs:
        if not c.checkpoint.is_file():
            raise FileNotFoundError(c.checkpoint)
    samples={category:load_validation_samples(category) for category in COUNTS}
    summaries,details=[],[]
    for c in configs:
        print(f'\n{c.model_id} | {c.image_size}px',flush=True)
        model=load_model(c)
        scores=[]
        for i,s in enumerate(samples[c.category],1):
            score,_=predict(model,s['image_path'],c.image_size)
            scores.append(score)
            details.append(dict(model_id=c.model_id,category=c.category,model=c.model,seed=c.seed,image_size=c.image_size,filename=s['filename'],label=0,anomaly_score=score))
            if i%50==0 or i==len(samples[c.category]):
                print(f'{i}/{len(samples[c.category])}',flush=True)
        a=np.asarray(scores,dtype=np.float64)
        assert np.isfinite(a).all()
        threshold=float(np.percentile(a,95,method='linear'))
        fp=int((a>=threshold).sum())
        with c.checkpoint.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        summaries.append(dict(model_id=c.model_id,category=c.category,model=c.model,seed=c.seed,image_size=c.image_size,checkpoint=c.checkpoint.relative_to(ROOT).as_posix(),checkpoint_sha256=digest,method='normal_validation_percentile',percentile=95,validation_count=len(a),threshold=threshold,min_score=float(a.min()),max_score=float(a.max()),mean_score=float(a.mean()),std_score=float(a.std()),median_score=float(np.median(a)),validation_false_positives=fp,validation_fpr=fp/len(a)))
        print(f'Threshold: {threshold:.6f} | FPR: {fp/len(a):.2%}',flush=True)
        del model
        gc.collect()
        if DEVICE=='cuda':
            torch.cuda.empty_cache()
    assert len(summaries)==27 and len(details)==4157
    summary=pd.DataFrame(summaries)
    detail=pd.DataFrame(details)
    assert not detail.duplicated(['model_id','filename']).any()
    folder=OUT/'calibration'
    folder.mkdir(parents=True,exist_ok=True)
    summary.to_csv(folder/'calibrated_thresholds.csv',index=False)
    detail.to_csv(folder/'validation_scores.csv',index=False)
    print(summary[['model_id','validation_count','threshold','validation_fpr']].to_string(index=False))
    print('CALIBRATION: PASS - 27 models, 4157 scores')
    print(folder)

if __name__=='__main__':
    main()

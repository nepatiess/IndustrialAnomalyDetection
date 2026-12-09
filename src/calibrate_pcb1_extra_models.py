import gc
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from controlled_common import OUT, ROOT, DEVICE, ModelConfig, load_model, load_validation_samples, predict


def main():
    audit = json.loads((OUT/'audit/extra_models_verification_all.json').read_text(encoding='utf-8-sig'))
    assert audit['passed'] and audit['model_count'] == 8
    configs = [ModelConfig('pcb1', name, 42, size, OUT/'extra_models'/name/'pcb1/baseline_memory_bank.pt', bank) for name,size,bank in [('bank8192',256,8192),('resolution384',384,2048),('resolution384_patch256',384,2048)]]
    samples = load_validation_samples('pcb1')
    assert len(samples)==181 and all(s['label']==0 for s in samples)
    summaries, details = [], []
    for c in configs:
        checkpoint = torch.load(c.checkpoint,map_location='cpu',weights_only=True)
        tensor = checkpoint['memory_bank'].contiguous()
        assert hashlib.sha256(tensor.numpy().tobytes()).hexdigest()==audit['categories']['pcb1'][c.model]['tensor_sha256']
        del tensor, checkpoint
        with c.checkpoint.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        print(f'\n{c.model_id} | {c.image_size}px',flush=True)
        model=load_model(c)
        scores=[]
        for i,s in enumerate(samples,1):
            score,_=predict(model,s['image_path'],c.image_size)
            scores.append(score)
            details.append(dict(model_id=c.model_id,category=c.category,model=c.model,seed=c.seed,image_size=c.image_size,filename=s['filename'],label=0,anomaly_score=score))
            if i%50==0 or i==len(samples):
                print(f'{i}/{len(samples)}',flush=True)
        a=np.asarray(scores,dtype=np.float64)
        assert len(a)==181 and np.isfinite(a).all()
        threshold=float(np.percentile(a,95,method='linear'))
        fp=int((a>=threshold).sum())
        summaries.append(dict(model_id=c.model_id,category=c.category,model=c.model,seed=c.seed,image_size=c.image_size,checkpoint=c.checkpoint.relative_to(ROOT).as_posix(),checkpoint_sha256=digest,method='normal_validation_percentile',percentile=95,validation_count=len(a),threshold=threshold,min_score=float(a.min()),max_score=float(a.max()),mean_score=float(a.mean()),std_score=float(a.std()),median_score=float(np.median(a)),validation_false_positives=fp,validation_fpr=fp/len(a)))
        print(f'Threshold: {threshold:.6f} | FPR: {fp/len(a):.2%}',flush=True)
        del model
        gc.collect()
        if DEVICE=='cuda':
            torch.cuda.empty_cache()
    assert len(summaries)==3 and len(details)==543
    summary=pd.DataFrame(summaries)
    detail=pd.DataFrame(details)
    assert summary.model_id.is_unique and not detail.duplicated(['model_id','filename']).any()
    folder=OUT/'pcb1_exploratory/calibration'
    folder.mkdir(parents=True,exist_ok=True)
    summary.to_csv(folder/'calibrated_thresholds.csv',index=False)
    detail.to_csv(folder/'validation_scores.csv',index=False)
    print(summary[['model_id','validation_count','threshold','validation_fpr']].to_string(index=False))
    print('PCB1 EXTRA CALIBRATION: PASS - 3 models, 543 scores')
    print(folder)

if __name__=='__main__':
    main()

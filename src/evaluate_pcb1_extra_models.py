import gc
import hashlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from controlled_common import OUT, ROOT, DEVICE, COUNTS, ModelConfig, load_model, load_test_samples, load_mask, predict


def main():
    configs = [ModelConfig('pcb1', name, 42, size, OUT/'extra_models'/name/'pcb1/baseline_memory_bank.pt', bank) for name,size,bank in [('bank8192',256,8192),('resolution384',384,2048),('resolution384_patch256',384,2048)]]
    calibration = pd.read_csv(OUT/'pcb1_exploratory/calibration/calibrated_thresholds.csv', float_precision='round_trip')
    assert calibration.model_id.is_unique and set(calibration.model_id)=={c.model_id for c in configs}
    calibration = calibration.set_index('model_id')
    for c in configs:
        r = calibration.loc[c.model_id]
        assert r.checkpoint == c.checkpoint.relative_to(ROOT).as_posix()
        assert r.category == c.category and r.model == c.model and r.seed == c.seed and r.image_size == c.image_size
        assert r.method == 'normal_validation_percentile' and r.percentile == 95 and r.validation_count == COUNTS[c.category][0]
        assert np.isfinite(r.threshold)
        with c.checkpoint.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest() == r.checkpoint_sha256, c.model_id
    samples = {'pcb1': load_test_samples('pcb1')}
    assert len(samples['pcb1']) == 200 and sum(s['label'] for s in samples['pcb1']) == 100
    summaries, details = [], []
    for c in configs:
        r = calibration.loc[c.model_id]
        threshold = float(r.threshold)
        print(f'\n{c.model_id} | {c.image_size}px | threshold={threshold:.6f}',flush=True)
        model = load_model(c)
        scores, labels, pixel_scores, pixel_labels = [], [], [], []
        base = dict(model_id=c.model_id,category=c.category,model=c.model,seed=c.seed,image_size=c.image_size,threshold=threshold,checkpoint_sha256=r.checkpoint_sha256)
        for i,s in enumerate(samples[c.category],1):
            score, amap = predict(model,s['image_path'],c.image_size)
            # Common pixel evaluation grid for all input resolutions.
            if amap.shape != (256,256):
                amap = np.asarray(Image.fromarray(amap.astype(np.float32)).resize((256,256),Image.Resampling.BILINEAR))
            mask = load_mask(s['mask_path'],(256,256))
            assert np.isfinite(amap).all()
            if s['label'] and not mask.any():
                raise RuntimeError(f'Empty anomaly mask on evaluation grid: {s["filename"]}')
            pred = int(score >= threshold)
            labels.append(s['label']); scores.append(score)
            pixel_scores.append(amap.ravel()); pixel_labels.append(mask.ravel())
            details.append(dict(**base,filename=s['filename'],label=s['label'],anomaly_score=score,prediction=pred,result=('TP' if pred else 'FN') if s['label'] else ('FP' if pred else 'TN')))
            if i%50==0 or i==len(samples[c.category]): print(f'{i}/{len(samples[c.category])}',flush=True)
        y=np.asarray(labels); a=np.asarray(scores); p=a>=threshold
        tn,fp,fn,tp=map(int,confusion_matrix(y,p,labels=[0,1]).ravel())
        recall=tp/(tp+fn); fpr=fp/(fp+tn)
        summary=dict(**base,sample_count=len(y),pixel_grid=256,image_auroc=roc_auc_score(y,a),average_precision=average_precision_score(y,a),pixel_auroc=roc_auc_score(np.concatenate(pixel_labels),np.concatenate(pixel_scores)),accuracy=(tp+tn)/len(y),precision=tp/(tp+fp) if tp+fp else 0.,recall=recall,f1=2*tp/(2*tp+fp+fn),balanced_accuracy=(recall+1-fpr)/2,fpr=fpr,tn=tn,fp=fp,fn=fn,tp=tp)
        summaries.append(summary)
        print(f"Image AUROC={summary['image_auroc']:.4f} | Pixel AUROC={summary['pixel_auroc']:.4f} | F1={summary['f1']:.4f} | FPR={fpr:.4f}",flush=True)
        del model,pixel_scores,pixel_labels
        gc.collect()
        if DEVICE=='cuda': torch.cuda.empty_cache()
    summary=pd.DataFrame(summaries); detail=pd.DataFrame(details)
    assert len(summary)==3 and len(detail)==600 and not detail.duplicated(['model_id','filename']).any()
    folder=OUT/'pcb1_exploratory/test'; folder.mkdir(parents=True,exist_ok=True)
    summary.to_csv(folder/'pcb1_extra_test_summary.csv',index=False)
    detail.to_csv(folder/'pcb1_extra_test_predictions.csv',index=False)
    print(summary[['model_id','image_auroc','pixel_auroc','recall','f1','fpr']].to_string(index=False))
    print('PCB1 EXTRA TEST: PASS - 3 models, 600 predictions')
    print(folder)

if __name__=='__main__':
    main()

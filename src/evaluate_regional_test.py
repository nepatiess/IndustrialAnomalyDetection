import hashlib
import csv
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from controlled_common import OUT, ROOT, COUNTS, ModelConfig, load_model, load_test_samples, load_mask, predict, SPLITS_PATH

BASE = OUT / 'regional_exploratory'

def main():
    c = ModelConfig('pcb1', 'regional', 42, 256, BASE/'models/pcb1/regional_memory_bank.pt', 2048)
    calibration = pd.read_csv(BASE/'calibration/calibrated_thresholds.csv', float_precision='round_trip')
    assert len(calibration) == 1
    r = calibration.iloc[0]
    assert r.model_id == c.model_id and r.checkpoint == c.checkpoint.relative_to(ROOT).as_posix()
    assert r.category == c.category and r.model == c.model and r.seed == c.seed and r.image_size == c.image_size
    assert r.method == 'normal_validation_percentile' and r.percentile == 95 and r.validation_count == COUNTS[c.category][0]
    assert np.isfinite(r.threshold)
    with c.checkpoint.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == r.checkpoint_sha256
    threshold = float(r.threshold)
    samples = load_test_samples('pcb1')
    assert len(samples) == 200 and sum(s['label'] for s in samples) == 100
    with SPLITS_PATH.open(encoding='utf-8-sig', newline='') as f:
        development = {r['image'] for r in csv.DictReader(f) if r['object']=='pcb1' and r['split'] in ('train','val')}
    assert not development.intersection(s['filename'] for s in samples)
    print(f'CHECKPOINT AND TEST SPLIT: PASS | threshold={threshold:.9f}', flush=True)
    model = load_model(c)
    scores, labels, pixel_scores, pixel_labels, details = [], [], [], [], []
    base = dict(model_id=c.model_id, category=c.category, model=c.model, seed=c.seed, image_size=c.image_size, threshold=threshold, checkpoint_sha256=r.checkpoint_sha256)
    for i, s in enumerate(samples, 1):
        score, amap = predict(model, s['image_path'], c.image_size)
        if amap.shape != (256,256):
            amap = np.asarray(Image.fromarray(amap.astype(np.float32)).resize((256,256), Image.Resampling.BILINEAR))
        mask = load_mask(s['mask_path'], (256,256))
        assert np.isfinite(amap).all()
        if s['label'] and not mask.any():
            raise RuntimeError(f'Empty anomaly mask: {s["filename"]}')
        pred = int(score >= threshold)
        labels.append(s['label']); scores.append(score)
        pixel_scores.append(amap.ravel()); pixel_labels.append(mask.ravel())
        details.append(dict(**base, filename=s['filename'], label=s['label'], anomaly_score=score, prediction=pred, result=('TP' if pred else 'FN') if s['label'] else ('FP' if pred else 'TN')))
        if i%50==0 or i==len(samples): print(f'{i}/{len(samples)}', flush=True)
    y=np.asarray(labels); a=np.asarray(scores); p=a>=threshold
    tn,fp,fn,tp=map(int,confusion_matrix(y,p,labels=[0,1]).ravel())
    recall=tp/(tp+fn); fpr=fp/(fp+tn)
    summary=dict(**base,sample_count=len(y),pixel_grid=256,image_auroc=roc_auc_score(y,a),average_precision=average_precision_score(y,a),pixel_auroc=roc_auc_score(np.concatenate(pixel_labels),np.concatenate(pixel_scores)),accuracy=(tp+tn)/len(y),precision=tp/(tp+fp) if tp+fp else 0.,recall=recall,f1=2*tp/(2*tp+fp+fn),balanced_accuracy=(recall+1-fpr)/2,fpr=fpr,tn=tn,fp=fp,fn=fn,tp=tp)
    detail=pd.DataFrame(details)
    assert len(detail)==200 and detail.filename.is_unique
    folder=BASE/'test'; folder.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([summary]).to_csv(folder/'regional_test_summary.csv',index=False)
    detail.to_csv(folder/'regional_test_predictions.csv',index=False)
    for k,v in summary.items(): print(f'{k}: {v}')
    print('REGIONAL TEST: PASS - 1 model, 200 predictions')
    print(folder)

if __name__=='__main__':
    main()

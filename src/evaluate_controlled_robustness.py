import gc
import json
import time
from controlled_lighting import CONDITIONS, KNOWN, apply_lighting
from controlled_common import preprocess
import hashlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from controlled_common import OUT, ROOT, DEVICE, COUNTS, get_model_configs, load_model, load_test_samples, load_mask, predict


def main():
    all_configs = get_model_configs()
    configs = [c for c in all_configs if c.model in ("baseline","lighting","padim")]
    assert len(configs)==21
    calibration = pd.read_csv(OUT/'calibration/calibrated_thresholds.csv', float_precision='round_trip')
    assert calibration.model_id.is_unique and set(calibration.model_id)=={c.model_id for c in all_configs}
    calibration = calibration.set_index('model_id')
    for c in configs:
        r = calibration.loc[c.model_id]
        assert r.checkpoint == c.checkpoint.relative_to(ROOT).as_posix()
        assert r.category == c.category and r.model == c.model and r.seed == c.seed and r.image_size == c.image_size
        assert r.method == 'normal_validation_percentile' and r.percentile == 95 and r.validation_count == COUNTS[c.category][0]
        assert np.isfinite(r.threshold)
        with c.checkpoint.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest() == r.checkpoint_sha256, c.model_id
    samples = {k:load_test_samples(k) for k in COUNTS}
    summaries, details = [], []
    folder=OUT/"robustness"; folder.mkdir(parents=True,exist_ok=True)
    reference=pd.read_csv(OUT/"test/controlled_test_summary.csv").set_index("model_id")
    original=pd.read_csv(OUT/"test/controlled_test_predictions.csv").set_index(["model_id","filename"])
    protocol=dict(conditions=list(CONDITIONS), known=list(KNOWN), resize="bilinear_256_before_lighting", fixed_threshold=True, shadow=[.4,.75,.5,.25,.4], shifted_shadow=[.6,.30,.65,.25,.4], combined_dark_contrast=[.7,.8], combined_bright_shadow=[1.3,.6])
    (folder/"experiment_protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    for c in configs:
        r = calibration.loc[c.model_id]
        threshold = float(r.threshold)
        print(f'\n{c.model_id} | {c.image_size}px | threshold={threshold:.6f}',flush=True)
        model = load_model(c)
        for condition in CONDITIONS:
            print(condition,flush=True)
            scores, labels, pixel_scores, pixel_labels = [], [], [], []
            base = dict(condition=condition,condition_group="known" if condition in KNOWN else "unseen",model_id=c.model_id,category=c.category,model=c.model,seed=c.seed,image_size=c.image_size,threshold=threshold,checkpoint_sha256=r.checkpoint_sha256)
            for i,s in enumerate(samples[c.category],1):
                with Image.open(s['image_path']) as source:
                    tensor=preprocess(apply_lighting(source,condition),256)
                with torch.inference_mode():
                    output=model.model(tensor)
                score=float(output.pred_score.item()); amap=output.anomaly_map.squeeze().detach().cpu().numpy()
                assert np.isfinite(score) and amap.ndim==2
                if condition=='original':
                    old=original.loc[(c.model_id,s['filename'])]
                    assert np.isclose(score,old.anomaly_score,rtol=1e-6,atol=1e-5) and int(score>=threshold)==old.prediction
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
            if condition=="original":
                for metric in ("image_auroc","pixel_auroc","f1","fpr"):
                    assert np.isclose(summary[metric],reference.loc[c.model_id,metric],atol=1e-6), (c.model_id,metric)
            summaries.append(summary)
            print(f"Image AUROC={summary['image_auroc']:.4f} | Pixel AUROC={summary['pixel_auroc']:.4f} | F1={summary['f1']:.4f} | FPR={fpr:.4f}",flush=True)
            pd.DataFrame(summaries).to_csv(folder/"partial_summary.csv",index=False)
            pd.DataFrame(details).to_csv(folder/"partial_predictions.csv",index=False)
        del model,pixel_scores,pixel_labels
        gc.collect()
        if DEVICE=='cuda': torch.cuda.empty_cache()
    summary=pd.DataFrame(summaries); detail=pd.DataFrame(details)
    assert len(summary)==273 and len(detail)==50960 and not detail.duplicated(['model_id','condition','filename']).any()
    folder=OUT/'robustness'; folder.mkdir(parents=True,exist_ok=True)
    summary.to_csv(folder/'controlled_robustness_summary.csv',index=False)
    detail.to_csv(folder/'controlled_robustness_predictions.csv',index=False)
    print(summary[['model_id','image_auroc','pixel_auroc','f1','fpr']].to_string(index=False))
    print('ROBUSTNESS: PASS - 273 combinations, 50960 predictions')
    print(folder)

if __name__=='__main__':
    main()

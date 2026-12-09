from pathlib import Path
import gc
import hashlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from controlled_common import ROOT, OUT, VISA_ROOT, get_model_configs, get_pcb1_extra_configs, load_model, predict, load_validation_samples

PILOT = OUT/'surface_severity_pilot'
DEST = OUT/'surface_map_diagnostics'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    manifest = pd.read_csv(PILOT/'manifest.csv')
    assert len(manifest)==108
    assert not manifest.duplicated(['category','source_image','kind','severity']).any()
    for _, g in manifest.groupby(['category','source_image','kind']):
        assert set(g.severity)=={'mild','medium','strong'} and g.placement_sha256.nunique()==1
    cal = pd.concat([pd.read_csv(OUT/'calibration/calibrated_thresholds.csv'),pd.read_csv(OUT/'pcb1_exploratory/calibration/calibrated_thresholds.csv')]).set_index('model_id')
    configs = get_model_configs()+get_pcb1_extra_configs()
    assert len(configs)==30 and cal.index.is_unique and set(cal.index)=={c.model_id for c in configs}
    DEST.mkdir(parents=True,exist_ok=True)
    records=[]
    for c in configs:
        subset=manifest[manifest.category==c.category]
        assert len(subset)==36 and subset.source_image.nunique()==4
        valid={s['filename'] for s in load_validation_samples(c.category)}
        assert set(subset.source_image)<=valid
        assert sha(c.checkpoint)==cal.loc[c.model_id,'checkpoint_sha256']
        threshold=float(cal.loc[c.model_id,'threshold'])
        model=load_model(c)
        for source, group in subset.groupby('source_image'):
            path=VISA_ROOT/source
            assert set(group.source_sha256)=={sha(path)}
            original_score, original_map=predict(model,path,c.image_size)
            for r in group.itertuples():
                score, amap=predict(model,ROOT/r.image,c.image_size)
                assert amap.shape==original_map.shape
                with Image.open(ROOT/r.mask) as im:
                    mask=np.asarray(im.convert('L').resize((amap.shape[1],amap.shape[0]),Image.Resampling.BOX))>0
                # BOX on binary masks preserves fractional coverage (rounded to uint8).
                assert mask.any() and (~mask).any(), r.image
                delta=amap-original_map
                inside=float(amap[mask].mean()); orig_inside=float(original_map[mask].mean())
                outside=float(amap[~mask].max())
                records.append(dict(model_id=c.model_id,category=c.category,model=c.model,seed=c.seed,image_size=c.image_size,source_image=source,kind=r.kind,severity=r.severity,map_height=amap.shape[0],map_width=amap.shape[1],mask_pixels=int(mask.sum()),threshold=threshold,original_score=original_score,anomaly_score=score,global_score_delta=score-original_score,original_inside_mean=orig_inside,inside_mean=inside,inside_max=float(amap[mask].max()),original_inside_max=float(original_map[mask].max()),outside_max=outside,original_outside_max=float(original_map[~mask].max()),local_mean_delta=float(delta[mask].mean()),local_max_delta=float(delta[mask].max()),outside_mean_delta=float(delta[~mask].mean()),peak_inside=int(mask.flat[amap.argmax()]),original_peak_inside=int(mask.flat[original_map.argmax()]),inside_minus_outside_max=float(amap[mask].max())-outside,normal_to_anomaly=int(original_score<threshold<=score)))
        del model
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        print(c.model_id,'PASS - 36 paired comparisons',flush=True)
    df=pd.DataFrame(records)
    assert len(df)==1080 and not df.duplicated(['model_id','source_image','kind','severity']).any()
    assert np.isfinite(df.select_dtypes(include='number').to_numpy()).all()
    keys=['model_id','category','model','seed','image_size','kind','severity']
    metrics=['local_mean_delta','local_max_delta','outside_mean_delta','global_score_delta','inside_minus_outside_max','peak_inside','original_peak_inside','normal_to_anomaly']
    summary=df.groupby(keys,as_index=False)[metrics].mean()
    assert len(summary)==270
    df.to_csv(DEST/'map_diagnostics.csv',index=False)
    summary.to_csv(DEST/'map_diagnostics_summary.csv',index=False)
    overall=df.groupby(['model_id'],as_index=False)[metrics].mean()
    overall.to_csv(DEST/'map_diagnostics_overall.csv',index=False)
    print(overall.to_string(index=False))
    print('MAP DIAGNOSTICS: PASS - 30 models, 1080 paired comparisons, 270 grouped summaries')

if __name__=='__main__':
    main()

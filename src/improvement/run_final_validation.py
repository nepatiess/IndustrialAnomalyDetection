import gc, json, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import cv2
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
import evaluate_raw_scoring as r
import evaluate_feature_layers as l
import evaluate_dinov2_patchcore as d
import evaluate_cutpaste_patchcore as c
import evaluate_regional_cutpaste_patchcore2 as reg
from controlled_common import load_test_samples, load_mask
from inspect_synthetic_regions_v2 import regions
from generate_surface_severity_pilot import placement
import generate_surface_severity_pilot as gen

DEST=l.BASE/'final_validation'
SIZE=256
CATS=('candle','capsules','pcb1')

def synthetic(cat, partitions):
    val={s['filename']:s for s in r.load_validation_samples(cat)}
    p=partitions[cat]
    names=sorted(set(p['normal_check'])-set(p['pilot']))
    folder=r.OUT/'sam_capsules_holdout_v3'
    if cat=='capsules':
        names=[n for n in names if (folder/f'{Path(n).stem}_safe_regions.npz').is_file()]
    rng=np.random.default_rng(2027); gen.RNG=rng
    rng.shuffle(names)
    out=[]; count=0
    for name in names:
        source=val[name]['image_path']
        with Image.open(source) as im: rgb=np.array(im.convert('RGB'))
        if cat=='capsules':
            with np.load(folder/f'{source.stem}_safe_regions.npz',allow_pickle=False) as z: safe=z['masks'].any(axis=0)
        else:
            mask,_,_=regions(rgb,cat)
            safe=cv2.distanceTransform((mask>0).astype('uint8'),cv2.DIST_L2,5)>=max(3,min(rgb.shape[:2])*.012)
        try: placements=[placement(safe,k) for k in gen.KINDS]
        except ValueError: continue
        out.append(dict(filename=name,image_path=source,mask_path=None,label=0,source=name))
        for kind,(sel,alpha) in zip(gen.KINDS,placements):
            original=rgb[sel].astype('float32')
            for level,(scratch,spot,color) in gen.LEVELS.items():
                target=original*(1-scratch) if kind=='scratch' else original*(1-spot) if kind=='spot' else original+np.array([14,-12,8])*color
                arr=rgb.copy(); arr[sel]=np.clip(np.rint(original+alpha*(target-original)),0,255).astype('uint8')
                changed=np.any(arr!=rgb,axis=2); assert changed.any() and not (changed & ~safe).any()
                key=f'{cat}_{source.stem}_{kind}_{level}'; ip=DEST/'synthetic'/f'{key}.png'; mp=ip.with_name(key+'_mask.png')
                Image.fromarray(arr).save(ip); Image.fromarray(changed.astype('uint8')*255).save(mp)
                out.append(dict(filename=key,image_path=ip,mask_path=mp,label=1,source=name))
        count+=1
        if count==4: break
    if count==0: raise RuntimeError(f'No unused safe source for {cat}')
    print(f'{cat}: {count} new synthetic source images',flush=True)
    return out

def select():
    specs=[('candle','baseline','baseline'),('candle','dino','DINOv2'),('candle','layer','L23'),('capsules','baseline','baseline'),('capsules','cut','cutpaste_v1'),('capsules','regional','imagenet_control'),('pcb1','baseline','baseline'),('pcb1','layer','L2'),('pcb1','dino','DINOv2')]
    paths={'baseline':r.DEST/'raw_scoring_summary.csv','dino':d.DEST/'dinov2_summary.csv','layer':l.EVALUATION/'feature_layer_summary.csv','cut':c.DEST/'cutpaste_summary.csv','regional':reg.DEST/'regional_summary.csv'}
    rows=[]
    for cat,family,config in specs:
        df=pd.read_csv(paths[family]); df=df[df.category==cat]
        df=df[df.model_id==f'{cat}/baseline/seed42'] if family=='baseline' else df[df.configuration==config]
        eligible=df[(df.normal_check_fpr<=.1)&(df.pilot_fpr==0)]
        pool=eligible if len(eligible) else df
        row=pool.sort_values(['pilot_recall','pilot_auroc','normal_check_fpr','method'],ascending=[False,False,True,True]).iloc[0] if len(eligible) else pool.sort_values(['pilot_auroc','pilot_recall','normal_check_fpr','method'],ascending=[False,False,True,True]).iloc[0]
        rows.append(dict(category=cat,family=family,configuration=config,method=row.method,threshold=float(row.threshold),pilot_eligible=bool(len(eligible)),model_id=row.model_id))
    return rows

@torch.inference_mode()
def evaluate(spec,samples,checkpoints):
    cat,family,config,method,threshold=[spec[k] for k in ('category','family','configuration','method','threshold')]
    captured={}; hook=None
    if family=='baseline':
        cfg=next(x for x in r.get_model_configs() if x.category==cat and x.model=='baseline' and x.seed==42); model=r.load_model(cfg); size=cfg.image_size
    elif family=='layer': model=l.load_layer_model(cat,config,checkpoints[(cat,config)]); size=256
    elif family=='dino':
        model,transform,data_config=d.create_backbone(); bank,_,_,ck=d.load_checkpoint(cat); assert list(data_config['mean'])==ck['mean'] and list(data_config['std'])==ck['std']
    elif family=='cut': model,bank,_=c.load_checkpoint(cat,config)
    else: model,bank,_=reg.load_model(config)
    if family in ('baseline','layer'):
        def capture(module,args): captured['raw']=args[0].detach().clone()
        hook=model.model.anomaly_map_generator.register_forward_pre_hook(capture)
    sigma=int(method.split('_')[1]) if method.startswith('blur_') else 4
    generator=l.AnomalyMapGenerator(sigma=sigma).to(r.DEVICE).eval() if sigma else None
    records=[]; maps=[]; masks=[]
    for i,s in enumerate(samples,1):
        torch.cuda.synchronize(); start=time.perf_counter(); path=s['image_path']
        if family in ('baseline','layer'):
            with Image.open(path) as im: tensor=r.preprocess(im,size)
            output=model.model(tensor); raw=captured['raw']; original=output.pred_score.item()
        elif family=='dino':
            with Image.open(path) as im: tensor=transform(im.convert('RGB')).unsqueeze(0).to(r.DEVICE)
            patches,_=d.extract_features(model,tensor); original,raw=d.local_anomaly_scores(patches,bank)
        elif family=='cut': original,raw=c.anomaly_scores(c.extract_features(model,c.preprocess(path)),bank); original=original.item()
        else:
            image=reg.load_image(path); merged=torch.full((256,256),-float('inf'),device=r.DEVICE); scores=[]
            for index,(x,y) in enumerate(reg.POSITIONS):
                score,local=c.anomaly_scores(reg.extract_features(model,reg.tile_tensor(image,index)),bank); scores.append(score)
                local=F.interpolate(local,size=(reg.TILE_SIZE,reg.TILE_SIZE),mode='nearest')[0,0]; region=merged[y:y+reg.TILE_SIZE,x:x+reg.TILE_SIZE]; region.copy_(torch.maximum(region,local))
            raw=merged[None,None]; original=torch.stack(scores).max().item()
        output_size=(size,size) if family in ('baseline','layer') else (256,256)
        amap=F.interpolate(raw,size=output_size,mode='nearest') if sigma==0 else generator(raw,output_size)
        raw_np=raw.squeeze().cpu().numpy(); map_np=amap.squeeze().cpu().numpy()
        score=r.calculate_scores(float(original),raw_np,{sigma:map_np})[method]
        if method.startswith('raw_'): amap=F.interpolate(raw,size=(256,256),mode='nearest')
        elif output_size!=(256,256): amap=F.interpolate(amap,size=(256,256),mode='bilinear',align_corners=False)
        arr=amap.squeeze().cpu().numpy().astype('float32'); assert np.isfinite(arr).all()
        torch.cuda.synchronize(); ms=(time.perf_counter()-start)*1000
        mask=load_mask(s['mask_path'],(256,256)); maps.append(arr); masks.append(mask)
        records.append(dict(**spec,filename=s['filename'],label=s['label'],score=score,prediction=int(score>threshold),inference_ms=ms))
        if i%50==0 or i==len(samples): print(f'{spec["model_id"]}: {i}/{len(samples)}',flush=True)
    if hook: hook.remove()
    del model; gc.collect(); torch.cuda.empty_cache()
    return records,np.stack(maps),np.stack(masks)

def pixel_metrics(maps,masks):
    # Histogram approximation: shared 4096 score bins, region-weighted PRO.
    n=4096; lo=float(maps.min()); hi=float(maps.max()); bins=np.clip(((maps-lo)/max(hi-lo,1e-12)*(n-1)).astype('int32'),0,n-1); pos=masks>0
    hp=np.bincount(bins[pos],minlength=n); hn=np.bincount(bins[~pos],minlength=n)
    if not hp.sum() or not hn.sum(): return dict(pixel_auroc=None,pixel_ap=None,aupro_30=None)
    tp=np.r_[0,np.cumsum(hp[::-1])]; fp=np.r_[0,np.cumsum(hn[::-1])]; tpr=tp/tp[-1]; fpr=fp/fp[-1]
    precision=np.divide(tp,tp+fp,out=np.ones_like(tp,dtype=float),where=(tp+fp)>0)
    pro=np.zeros(n); count=0
    for b,m in zip(bins,masks):
        k,labels=cv2.connectedComponents(m.astype('uint8'),connectivity=8)
        for j in range(1,k):
            v=b[labels==j]; pro+=np.bincount(v,minlength=n)/len(v); count+=1
    curve=np.r_[0,np.cumsum(pro[::-1])/count]; idx=np.searchsorted(fpr,.3,side='right'); x=np.r_[fpr[:idx],.3]; y=np.r_[curve[:idx],np.interp(.3,fpr,curve)]
    return dict(pixel_auroc=float(np.trapezoid(tpr,fpr)),pixel_ap=float(np.sum(np.diff(tpr)*precision[1:])),aupro_30=float(np.trapezoid(y,x)/.3))

def main():
    torch.set_num_threads(2); torch.set_num_interop_threads(1); assert torch.cuda.is_available()
    DEST.mkdir(parents=True,exist_ok=True); (DEST/'synthetic').mkdir(exist_ok=True)
    specs=select(); pd.DataFrame(specs).to_csv(DEST/'frozen_candidates.csv',index=False)
    partitions=json.loads((r.OUT/'adaptive_scoring/partitions.json').read_text(encoding='utf-8'))
    samples={cat:synthetic(cat,partitions) for cat in CATS}; checkpoints=l.discover_checkpoints(); summaries=[]
    for spec in specs:
        for split,items in [('new_synthetic',samples[spec['category']]),('official_test_exploratory',load_test_samples(spec['category']))]:
            key=spec['model_id'].replace('/','_')+'_'+split
            records,maps,masks=evaluate(spec,items,checkpoints); df=pd.DataFrame(records); df.to_csv(DEST/(key+'_predictions.csv'),index=False)
            tn,fp,fn,tp=confusion_matrix(df.label,df.prediction,labels=[0,1]).ravel()
            row=dict(**spec,split=split,images=len(df),image_auroc=roc_auc_score(df.label,df.score),image_ap=average_precision_score(df.label,df.score),recall=tp/(tp+fn),precision=tp/max(tp+fp,1),f1=2*tp/max(2*tp+fp+fn,1),fpr=fp/(fp+tn),mean_ms=df.inference_ms.mean(),tp=tp,fp=fp,fn=fn,tn=tn,**pixel_metrics(maps,masks)); summaries.append(row)
            pd.DataFrame(summaries).to_csv(DEST/'final_summary.csv',index=False); del maps,masks
    print(pd.DataFrame(summaries)[['model_id','split','image_auroc','recall','precision','f1','fpr','pixel_auroc','pixel_ap','aupro_30']].to_string(index=False))
    print('FINAL VALIDATION: PASS')

if __name__=='__main__': main()

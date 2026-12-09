from pathlib import Path
import hashlib
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from inspect_synthetic_regions_v2 import regions

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/controlled_experiment'
OUT = BASE / 'surface_severity_pilot'
RNG = np.random.default_rng(42)
KINDS = ('scratch', 'spot', 'color_shift')
LEVELS = {'mild': (0.15, 0.08, 0.5), 'medium': (0.28, 0.14, 1.0), 'strong': (0.45, 0.25, 2.0)}

def placement(safe, kind):
    h, w = safe.shape
    scale = min(h,w)/256
    ys,xs = np.where(safe)
    if not len(xs):
        raise ValueError('Empty safe region')
    for _ in range(1000):
        i = RNG.integers(len(xs)); x,y = int(xs[i]),int(ys[i])
        mask = np.zeros((h,w),np.uint8)
        if kind == 'scratch':
            angle = RNG.uniform(0,2*np.pi)
            length = RNG.uniform(8,16)*scale
            dx,dy = np.cos(angle)*length/2,np.sin(angle)*length/2
            cv2.line(mask,(round(x-dx),round(y-dy)),(round(x+dx),round(y+dy)),255,max(1,round(scale)))
        else:
            cv2.ellipse(mask,(x,y),(max(1,round(RNG.uniform(3,6)*scale)),max(1,round(RNG.uniform(2,4)*scale))),float(RNG.uniform(0,180)),0,360,255,-1)
        sel = mask>0
        if sel.any() and not np.any(sel & ~safe):
            alpha = np.minimum(cv2.distanceTransform(mask,cv2.DIST_L2,5)/max(1.,scale),1.)[sel,None]
            return sel,alpha
    raise ValueError('No valid placement')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    df = pd.read_csv(ROOT/'configs/splits/visa_splits_seed42.csv')
    records=[]
    for category in ('candle','capsules','pcb1'):
        rows=df[(df.object==category)&(df.split=='val')&(df.label=='normal')].sort_values('image')
        assert len(rows)=={'candle':180,'capsules':109,'pcb1':181}[category]
        if category=='capsules':
            folder=BASE/'sam_capsules_holdout_v3'
            summary=pd.read_csv(folder/'sam_pilot_summary.csv')
            rows=rows[rows.image.isin(summary.source_image)]
            assert len(rows)==12
        for row in rows.sample(4,random_state=42).itertuples():
            source=ROOT/'datasets/VisA'/row.image
            with Image.open(source) as im:
                rgb=np.array(im.convert('RGB'))
            h,w=rgb.shape[:2]
            if category=='capsules':
                with np.load(folder/f'{source.stem}_safe_regions.npz',allow_pickle=False) as data:
                    masks=data['masks']
                assert masks.ndim==3 and masks.shape[1:]==(h,w)
                safe=np.any(masks,axis=0)
            else:
                mask,_,_=regions(rgb,category)
                dist=cv2.distanceTransform((mask>0).astype(np.uint8),cv2.DIST_L2,5)
                safe=dist>=max(3.,min(h,w)*.012)
            sheet=Image.new('RGB',(1200,780),'white'); draw=ImageDraw.Draw(sheet)
            for j,kind in enumerate(KINDS):
                sel,alpha=placement(safe,kind)
                ys,xs=np.where(sel)
                pad=max(10, int(max(xs.max()-xs.min(),ys.max()-ys.min())*.8))
                box=(max(0,int(xs.min())-pad),max(0,int(ys.min())-pad),min(w,int(xs.max())+pad+1),min(h,int(ys.max())+pad+1))
                def paste(arr,col,label):
                    im=ImageOps.contain(Image.fromarray(arr).crop(box),(290,230))
                    sheet.paste(im,(col*300+(300-im.width)//2,j*260+20))
                    draw.text((col*300+5,j*260+3),label,fill='black')
                paste(rgb,0,f'{kind} | original')
                original=rgb[sel].astype(np.float32)
                previous=None
                for col,(level,(scratch,spot,color)) in enumerate(LEVELS.items(),1):
                    target=original*(1-scratch) if kind=='scratch' else original*(1-spot) if kind=='spot' else original+np.array([14,-12,8])*color
                    out=rgb.copy(); out[sel]=np.clip(np.rint(original+alpha*(target-original)),0,255).astype(np.uint8)
                    changed=np.any(out!=rgb,axis=2)
                    assert changed.any() and not np.any(changed & ~safe) and not np.any(changed & ~sel)
                    delta=np.abs(out.astype(np.int16)-rgb.astype(np.int16))
                    if previous is not None:
                        assert np.all(delta>=previous) and delta.sum()>previous.sum()
                    previous=delta
                    key=f'{category}_{source.stem}_{kind}_{level}'
                    ip=OUT/f'{key}.png'; mp=OUT/f'{key}_mask.png'
                    Image.fromarray(out).save(ip); Image.fromarray(changed.astype(np.uint8)*255).save(mp)
                    with Image.open(ip) as saved, Image.open(mp) as sm:
                        assert np.array_equal(np.any(np.array(saved)!=rgb,axis=2),np.array(sm)>0)
                    records.append(dict(category=category,source_image=row.image,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),kind=kind,severity=level,image=ip.relative_to(ROOT).as_posix(),mask=mp.relative_to(ROOT).as_posix(),placement_sha256=hashlib.sha256(sel.tobytes()).hexdigest(),changed_pixels=int(changed.sum()),safe_pixels=int(safe.sum()),mean_abs_delta=float(delta[sel].mean()),seed=42))
                    paste(out,col,level)
                    print(key,'PASS',int(changed.sum()),flush=True)
            sheet.save(OUT/f'{category}_{source.stem}_preview.png')
    manifest=pd.DataFrame(records)
    assert len(manifest)==108
    assert (manifest.groupby(['category','source_image','kind']).placement_sha256.nunique()==1).all()
    manifest.to_csv(OUT/'manifest.csv',index=False)
    print('SEVERITY PILOT: PASS - 108 images, 108 masks, 36 matched placements, 12 previews')

if __name__=='__main__':
    main()

from pathlib import Path
import hashlib
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from inspect_synthetic_regions_v2 import regions

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/controlled_experiment'
OUT = BASE / 'surface_defect_pilot'
RNG = np.random.default_rng(42)
KINDS = ('scratch', 'spot', 'color_shift')

def defect(rgb, safe, kind):
    h,w = safe.shape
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
        if not sel.any() or np.any(sel & ~safe):
            continue
        alpha = cv2.distanceTransform(mask,cv2.DIST_L2,5)
        alpha = np.minimum(alpha/max(1.,scale),1.)[sel,None]
        original = rgb[sel].astype(np.float32)
        target = original*(0.72 if kind=='scratch' else 0.86) if kind!='color_shift' else original+np.array([14,-12,8])
        out = rgb.copy(); out[sel] = np.clip(np.rint(original+alpha*(target-original)),0,255).astype(np.uint8)
        changed = np.any(out!=rgb,axis=2)
        assert not np.any(changed & ~safe)
        if changed.any():
            return out,changed
    raise ValueError('No valid defect placement after 1000 attempts')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    df = pd.read_csv(ROOT/'configs/splits/visa_splits_seed42.csv')
    records=[]; failures=[]
    for category in ('candle','capsules','pcb1'):
        rows=df[(df.object==category)&(df.split=='val')&(df.label=='normal')].sort_values('image')
        assert len(rows)=={'candle':180,'capsules':109,'pcb1':181}[category]
        if category=='capsules':
            folder=BASE/'sam_capsules_holdout_v3'
            summary=pd.read_csv(folder/'sam_pilot_summary.csv')
            rows=rows[rows.image.isin(summary.source_image)]
            assert len(rows)==12
        rows=rows.sample(4,random_state=42)
        sheet=Image.new('RGB',(1000,4*260),'white'); draw=ImageDraw.Draw(sheet)
        for i,row in enumerate(rows.itertuples()):
            source=ROOT/'datasets/VisA'/row.image
            rgb=np.array(Image.open(source).convert('RGB')); h,w=rgb.shape[:2]
            stem=source.stem
            if category=='capsules':
                with np.load(folder/f'{stem}_safe_regions.npz',allow_pickle=False) as data:
                    masks=data['masks']
                assert masks.ndim==3 and masks.shape[1:]==(h,w)
                safe=np.any(masks,axis=0)
            else:
                mask,_,_=regions(rgb,category)
                dist=cv2.distanceTransform((mask>0).astype(np.uint8),cv2.DIST_L2,5)
                safe=dist>=max(3.,min(h,w)*.012)
            def paste(arr,col):
                im=Image.fromarray(arr)
                sheet.paste(ImageOps.contain(im,(250,230)),(col*250,i*260))
            paste(rgb,0)
            draw.text((4,i*260+232),source.name,fill='black')
            for j,kind in enumerate(KINDS,1):
                key=f'{category}_{stem}_{kind}'
                try:
                    out,changed=defect(rgb,safe,kind)
                except ValueError as e:
                    failures.append(dict(category=category,source_image=row.image,kind=kind,error=str(e)))
                    continue
                image_path=OUT/f'{key}.png'; mask_path=OUT/f'{key}_mask.png'
                Image.fromarray(out).save(image_path); Image.fromarray(changed.astype(np.uint8)*255).save(mask_path)
                assert np.array_equal(np.any(np.array(Image.open(image_path))!=rgb,axis=2),np.array(Image.open(mask_path))>0)
                paste(out,j); draw.text((j*250+4,i*260+232),kind,fill='black')
                records.append(dict(category=category,source_image=row.image,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),kind=kind,image=str(image_path.relative_to(ROOT)),mask=str(mask_path.relative_to(ROOT)),changed_pixels=int(changed.sum()),safe_pixels=int(safe.sum()),seed=42))
                print(key, 'PASS', int(changed.sum()),flush=True)
        sheet.save(OUT/f'{category}_preview.png')
    pd.DataFrame(records).to_csv(OUT/'manifest.csv',index=False)
    pd.DataFrame(failures,columns=['category','source_image','kind','error']).to_csv(OUT/'failures.csv',index=False)
    print(f'PILOT: {len(records)}/36 generated; failures={len(failures)}; visual review required')
    assert len(records)==36 and not failures

if __name__=='__main__':
    main()

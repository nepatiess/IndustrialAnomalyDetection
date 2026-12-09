from pathlib import Path
import argparse
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--holdout', action='store_true')
args = parser.parse_args()
OUT = ROOT / 'results/controlled_experiment' / ('sam_capsules_holdout_v3' if args.holdout else 'sam_capsules_pilot_v3')
OUT.mkdir(parents=True, exist_ok=True)
NAMES = ['448.JPG','069.JPG','042.JPG','487.JPG','347.JPG','385.JPG','146.JPG','249.JPG','544.JPG','071.JPG','453.JPG','454.JPG']
df = pd.read_csv(ROOT / 'configs/splits/visa_splits_seed42.csv')
rows = df[(df.object == 'capsules') & (df.split == 'val') & (df.label == 'normal')].copy()
rows['name'] = rows.image.map(lambda p: Path(p).name)
assert len(rows) == 109 and rows.name.is_unique
rows = rows.set_index('name')
rows = rows.drop(index=NAMES).sort_index().sample(12, random_state=2026) if args.holdout else rows.loc[NAMES]
assert torch.cuda.is_available()
model = sam_model_registry['vit_b'](checkpoint=str(ROOT / 'weights/sam/sam_vit_b_01ec64.pth')).to('cuda').eval()
generator = SamAutomaticMaskGenerator(model, points_per_side=32, points_per_batch=8, pred_iou_thresh=0.80, stability_score_thresh=0.85, crop_n_layers=0, min_mask_region_area=0)
rng = np.random.default_rng(42)
records, details = [], []
for i, (name, row) in enumerate(rows.iterrows()):
    with Image.open(ROOT / 'datasets/VisA' / row.image) as im:
        rgb = np.array(im.convert('RGB'))
    h,w = rgb.shape[:2]
    r,g,b = rgb.astype(np.int16).transpose(2,0,1)
    green = (g > r+12) & (g > b+20) & (g > 65)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    vivid = green & (hsv[:,:,1] >= 65) & (hsv[:,:,2] >= 95)
    with torch.inference_mode():
        proposals = generator.generate(rgb)
    candidates = []
    for idx,p in enumerate(proposals):
        m = p['segmentation']
        area = int(m.sum())
        if not area: continue
        frac = area/(h*w)
        gr = float(green[m].mean())
        vr = float(vivid[m].mean())
        contours,_ = cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours: continue
        contour = max(contours,key=cv2.contourArea)
        (_, _),(a,bside),_ = cv2.minAreaRect(contour)
        aspect = max(a,bside)/max(min(a,bside),1)
        fill = area/max(a*bside,1)
        solidity = cv2.contourArea(contour)/max(cv2.contourArea(cv2.convexHull(contour)),1)
        ys,xs = np.where(m)
        center = (float(xs.mean()),float(ys.mean()))
        score = float(p['predicted_iou']*p['stability_score']*(0.5+0.5*vr))
        d = dict(filename=name,proposal=idx,area_fraction=frac,green_ratio=gr,vivid_ratio=vr,aspect_ratio=aspect,fill=fill,solidity=solidity,score=score,status='candidate')
        details.append(d)
        if not 0.005 <= frac <= 0.028: d['status']='area'
        elif gr < 0.45 or vr < 0.35: d['status']='color'
        elif not 1.5 <= aspect <= 4.5: d['status']='aspect'
        elif not 0.60 <= fill <= 1.10 or solidity < 0.80: d['status']='shape'
        else: candidates.append((p,d,center,area))
    candidates.sort(key=lambda q:q[1]['score'],reverse=True)
    kept=[]
    for p,d,center,area in candidates:
        m=p['segmentation']
        duplicate=False
        for q,qd,qcenter,qa in kept:
            inter=np.count_nonzero(m & q['segmentation'])
            iou=inter/(area+qa-inter)
            overlap=inter/min(area,qa)
            distance=np.hypot(center[0]-qcenter[0],center[1]-qcenter[1])
            if iou > 0.30 or overlap > 0.40 or (overlap > 0.15 and distance < 0.35*np.sqrt(min(area,qa))):
                duplicate=True
                break
        d['status']='duplicate' if duplicate else 'kept'
        if not duplicate: kept.append((p,d,center,area))
    # Conservative shadow rejection: require parallel adjacent shapes AND
    # substantially darker, less vivid pixels in the suspected shadow.
    def geometry(item):
        p,d,center,area=item
        m=p['segmentation']
        ys,xs=np.where(m)
        pts=np.column_stack((xs,ys)).astype(np.float32)
        _,axes=cv2.PCACompute(pts,mean=None)
        u=axes[0]; v=np.array([-u[1],u[0]])
        length=float(np.ptp(pts@u)); width=float(np.ptp(pts@v))
        return u,length,width,float(np.median(hsv[:,:,2][m])),d['vivid_ratio']
    geom=[geometry(item) for item in kept]
    rejected=set()
    for j,item in enumerate(kept):
        u,l,w,brightness,vividness=geom[j]
        for k,other in enumerate(kept):
            if j==k: continue
            qu,ql,qw,qbright,qvivid=geom[k]
            delta=np.asarray(item[2])-np.asarray(other[2])
            along=abs(float(delta@qu))
            across=abs(float(delta@np.array([-qu[1],qu[0]])))
            if (abs(float(u@qu)) >= 0.94 and
                along <= 0.30*ql and 0.20*qw <= across <= 1.05*qw and
                0.65 <= l/max(ql,1) <= 1.35 and
                brightness <= 0.78*qbright and vividness <= qvivid-0.12):
                rejected.add(j)
                item[1]['status']='adjacent_shadow'
                item[1]['shadow_reference']=k+1
                break
    v2_count=len(kept)
    kept=[item for j,item in enumerate(kept) if j not in rejected]
    # Separate conservative interior masks for local synthetic defects.
    # Do not use these as full instance annotations or for object removal.
    safe=[]
    for p,d,center,area in kept:
        m=p['segmentation']
        dist=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)
        interior=(dist >= max(3.0,0.20*float(dist.max()))) & vivid
        safe.append(interior)
    np.savez_compressed(OUT/f'{Path(name).stem}_safe_regions.npz', masks=np.stack(safe) if safe else np.empty((0,h,w),dtype=bool))
    overlay=rgb.copy()
    colored=np.zeros_like(rgb)
    for j,(p,d,center,area) in enumerate(kept,1):
        m=p['segmentation']
        color=rng.integers(70,256,3,dtype=np.uint8)
        colored[m]=color
        overlay[m]=(0.55*rgb[m]+0.45*color).astype(np.uint8)
        contours,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay,contours,-1,(255,255,255),2)
        cv2.putText(overlay,str(j),tuple(map(int,center)),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)
    np.savez_compressed(OUT/f'{Path(name).stem}_masks.npz',masks=np.stack([p['segmentation'] for p,_,_,_ in kept]) if kept else np.empty((0,h,w),dtype=bool))
    sheet=Image.new('RGB',(1200,290),'white')
    for col,arr in enumerate((rgb,colored,overlay)):
        sheet.paste(Image.fromarray(arr).resize((400,267),Image.Resampling.BILINEAR if col!=1 else Image.Resampling.NEAREST),(400*col,0))
    ImageDraw.Draw(sheet).text((5,270),f'{name} | original / V3 candidate masks / overlay | candidates={len(kept)}',fill='black')
    sheet.save(OUT/f'{Path(name).stem}_sam.png')
    records.append(dict(filename=name,source_image=row.image,raw_masks=len(proposals),filtered_candidates=len(kept),v2_filter_count=v2_count,shadow_rejected=len(rejected)))
    print(f'{i+1}/12 {name}: raw={len(proposals)}, candidates={len(kept)}, shadow_rejected={len(rejected)}',flush=True)
    del proposals,candidates,kept
    torch.cuda.empty_cache()
summary=pd.DataFrame(records)
summary.to_csv(OUT/'sam_pilot_summary.csv',index=False)
pd.DataFrame(details).to_csv(OUT/'mask_filter_details.csv',index=False)
if not args.holdout:
    old_path=ROOT/'results/controlled_experiment/sam_capsules_pilot_v2/sam_pilot_summary.csv'
    if old_path.exists():
        old=pd.read_csv(old_path)
        comparison=old[['filename','filtered_candidates']].merge(summary[['filename','filtered_candidates','v2_filter_count','shadow_rejected']],on='filename',suffixes=('_v2','_v3'),validate='one_to_one')
        comparison['delta']=comparison.filtered_candidates_v3-comparison.filtered_candidates_v2
        comparison.to_csv(OUT/'v2_v3_comparison.csv',index=False)
        print(comparison.to_string(index=False))
print('SAM V3 PILOT COMPLETE - 12 images; candidates require visual verification')

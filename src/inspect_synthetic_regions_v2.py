from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/controlled_experiment/synthetic_pilot_v2'
OUT.mkdir(parents=True, exist_ok=True)

def kernel(n):
    n = max(3, int(n) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n,n))

def regions(rgb, category):
    h,w = rgb.shape[:2]
    r,g,b = rgb.astype(np.int16).transpose(2,0,1)
    if category == 'candle':
        raw = (r>140)&(g>95)&(b>45)&(r>g)&(g>b)
    elif category == 'capsules':
        raw = (g>r+12)&(g>b+20)&(g>65)
    else:
        raw = (b>r+25)&(g>r+20)&(b>65)
    raw = raw.astype(np.uint8)*255
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel(min(h,w)*(.004 if category=='capsules' else .008)))
    n,labels,stats,_ = cv2.connectedComponentsWithStats(closed)
    clean = np.zeros_like(raw)
    for j in range(1,n):
        if stats[j,cv2.CC_STAT_AREA] >= h*w*.0005:
            clean[labels==j]=255
    overlay=rgb.copy()
    note=''
    if category=='capsules':
        contours,_=cv2.findContours(clean,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        filled=np.zeros_like(clean)
        candidates=[]
        for c in contours:
            cv2.drawContours(filled,[c],-1,255,-1)
            area=cv2.contourArea(c)
            (_, _),(a,b),_=cv2.minAreaRect(c)
            if a*b>0 and .001*h*w<area<.035*h*w and 1.25<max(a,b)/max(1,min(a,b))<5 and area/(a*b)>.55:
                candidates.append(c)
        clean=filled
        note=f'capsule candidates={len(candidates)} (not verified instances)'
    if category=='pcb1':
        ys,xs=np.where(clean>0)
        if len(xs)==0:
            return clean,overlay,'FAIL: no board'
        x0,x1,y0,y1=xs.min(),xs.max(),ys.min(),ys.max()
        bw,bh=x1-x0+1,y1-y0+1
        left=int(x0+.32*bw); right=int(x0+.68*bw)
        depth=int(.45*bh)
        boxes=[(left,max(0,y0-depth),right,y0),(left,y1+1,right,min(h,y1+1+depth))]
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        scores=[]
        for l,t,rr,bb in boxes:
            roi=gray[t:bb,l:rr]
            if roi.size==0:
                scores.append(0.); continue
            response=cv2.morphologyEx(roi,cv2.MORPH_TOPHAT,kernel(max(5,bw*.025)))
            scores.append(float(np.percentile(response,95)))
        side=int(np.argmax(scores))
        note=f'pin ROI candidate={"top" if side==0 else "bottom"}; responses={scores[0]:.1f}/{scores[1]:.1f}'
    sel=clean>0
    overlay[sel]=(rgb[sel]*.55+np.array([255,40,40])*.45).astype(np.uint8)
    if category=='capsules':
        cv2.drawContours(overlay,candidates,-1,(0,255,255),3)
    elif category=='pcb1':
        for i,(l,t,rr,bb) in enumerate(boxes):
            cv2.rectangle(overlay,(l,t),(rr,bb),(0,255,0) if i==side else (255,220,0),4)
    return clean,overlay,note

def main():
    df=pd.read_csv(ROOT/'configs/splits/visa_splits_seed42.csv')
    records=[]
    for category in ('candle','capsules','pcb1'):
        rows=df[(df.object==category)&(df.split=='val')&(df.label=='normal')].sort_values('image').sample(12,random_state=42)
        for page in range(3):
            sheet=Image.new('RGB',(960,1080),'white'); draw=ImageDraw.Draw(sheet)
            for i,row in enumerate(rows.iloc[page*4:page*4+4].itertuples()):
                with Image.open(ROOT/'datasets/VisA'/row.image) as src:
                    rgb=np.array(src.convert('RGB'))
                mask,overlay,note=regions(rgb,category)
                for col,im in enumerate((rgb,np.repeat(mask[:,:,None],3,axis=2),overlay)):
                    sheet.paste(Image.fromarray(im).resize((320,245)),(col*320,i*270))
                msg=f'{Path(row.image).name} | coverage={(mask>0).mean():.3f} | {note}'
                draw.text((5,i*270+247),msg,fill='black'); print(category,msg)
                records.append(dict(category=category,source_image=row.image,coverage=float((mask>0).mean()),note=note))
            sheet.save(OUT/f'{category}_regions_{page+1}.png')
    pd.DataFrame(records).to_csv(OUT/'region_diagnostics.csv',index=False)
    print('REGION INSPECTION V2 COMPLETE - 36 images, 9 sheets')

if __name__=='__main__':
    main()

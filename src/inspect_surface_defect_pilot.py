from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/controlled_experiment/surface_defect_pilot'
OUT = BASE / 'closeups'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(BASE / 'manifest.csv')
    assert len(df) == 36 and not df.duplicated(['category','source_image','kind']).any()
    records = []
    for category, rows in df.groupby('category', sort=True):
        assert len(rows) == 12
        for page in range(3):
            sheet = Image.new('RGB', (1200, 4*260), 'white')
            draw = ImageDraw.Draw(sheet)
            for i, row in enumerate(rows.iloc[page*4:page*4+4].itertuples()):
                source = ROOT/'datasets/VisA'/row.source_image
                assert hashlib.sha256(source.read_bytes()).hexdigest() == row.source_sha256
                a = np.array(Image.open(source).convert('RGB'))
                b = np.array(Image.open(ROOT/row.image).convert('RGB'))
                m = np.array(Image.open(ROOT/row.mask).convert('L')) > 0
                assert a.shape == b.shape and m.shape == a.shape[:2]
                assert np.array_equal(m, np.any(a != b, axis=2)) and m.sum() == row.changed_pixels
                ys,xs = np.where(m)
                assert len(xs)
                h,w = m.shape
                x0,x1,y0,y1 = int(xs.min()),int(xs.max())+1,int(ys.min()),int(ys.max())+1
                side = max(48, 3*max(x1-x0,y1-y0))
                cx,cy = (x0+x1)//2,(y0+y1)//2
                box = (max(0,cx-side//2),max(0,cy-side//2),min(w,cx+side//2+1),min(h,cy+side//2+1))
                marked = Image.fromarray(b.copy())
                ImageDraw.Draw(marked).rectangle((max(0,x0-3),max(0,y0-3),min(w-1,x1+3),min(h-1,y1+3)),outline='red',width=2)
                panels = [Image.fromarray(a),Image.fromarray(b),Image.fromarray(m.astype(np.uint8)*255).convert('RGB'),marked]
                for j,(panel,label) in enumerate(zip(panels,['Original','Synthetic','Mask','Marked'])):
                    thumb=ImageOps.contain(panel.crop(box),(290,225),Image.Resampling.NEAREST if j==2 else Image.Resampling.BILINEAR)
                    sheet.paste(thumb,(j*300+(300-thumb.width)//2,i*260+20))
                    draw.text((j*300+5,i*260+3),label,fill='black')
                draw.text((5,i*260+245),f'{Path(row.source_image).name} | {row.kind} | changed pixels={m.sum()}',fill='black')
                rec=dict(category=category,source_image=row.source_image,kind=row.kind,changed_pixels=int(m.sum()))
                for size in (256,384):
                    ar=np.asarray(Image.fromarray(a).resize((size,size),Image.Resampling.BILINEAR)).astype(np.int16)
                    br=np.asarray(Image.fromarray(b).resize((size,size),Image.Resampling.BILINEAR)).astype(np.int16)
                    delta=np.abs(ar-br).max(axis=2)
                    rec[f'changed_{size}']=int((delta>0).sum())
                    rec[f'changed_ge5_{size}']=int((delta>=5).sum())
                    rec[f'max_delta_{size}']=int(delta.max())
                records.append(rec)
            sheet.save(OUT/f'{category}_closeup_{page+1}.png')
    result=pd.DataFrame(records)
    result.to_csv(OUT/'visibility_summary.csv',index=False)
    print(result[['category','kind','changed_256','changed_ge5_256','max_delta_256','changed_384','changed_ge5_384','max_delta_384']].to_string(index=False))
    print(f'CLOSEUP AUDIT: PASS - {len(result)} verified images, 9 sheets')
    print('Visibility metrics are diagnostic, not model detection results.')

if __name__ == '__main__':
    main()

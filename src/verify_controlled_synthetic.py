from pathlib import Path
import csv
import json
from collections import Counter
import numpy as np
from PIL import Image
from torchvision.transforms import v2, InterpolationMode

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets/synthetic_validation/candle_hard_controlled'
OUT = ROOT / 'results/controlled_experiment/audit/synthetic_verification.json'
RESIZE = v2.Resize((256, 256), interpolation=InterpolationMode.BILINEAR, antialias=True)

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def main():
    splits = read_csv(ROOT / 'configs/splits/visa_splits_seed42.csv')
    expected = [r['image'] for r in splits if r['object']=='candle' and r['split']=='val' and r['label']=='normal']
    excluded = {r['image'] for r in splits if r['split'] in ('train','test')}
    rows = read_csv(DATA / 'manifest.csv')
    require(len(expected)==len(set(expected))==len(rows)==180, 'Invalid sample counts')
    require(Counter(r['source_image'] for r in rows)==Counter(expected), 'Source manifest mismatch')
    require(not set(expected)&excluded, 'Split overlap')
    names = {r['filename'] for r in rows}
    require(len(names)==180, 'Duplicate filenames')
    for folder in ('images','masks'):
        require({p.name for p in (DATA/folder).glob('*.png')}==names, f'{folder}: file mismatch')
    counts = Counter(r['defect_type'] for r in rows)
    require(counts=={'low_contrast_spot':60,'thin_scratch':60,'color_shift':60}, 'Defect counts mismatch')
    details=[]
    for i,r in enumerate(rows,1):
        name=r['filename']
        require(int(r['seed'])==42, f'{name}: seed mismatch')
        with Image.open(ROOT/'datasets/VisA'/r['source_image']) as im:
            original=np.array(RESIZE(im.convert('RGB')))
        with Image.open(DATA/'images'/name) as im:
            require(im.mode=='RGB' and im.size==(256,256), f'{name}: image format')
            synthetic=np.array(im)
        with Image.open(DATA/'masks'/name) as im:
            require(im.mode=='L' and im.size==(256,256), f'{name}: mask format')
            raw=np.array(im)
        require(set(np.unique(raw)).issubset({0,255}), f'{name}: nonbinary mask')
        mask=raw>0
        require(mask.any() and not mask.all(), f'{name}: invalid mask area')
        changed=np.any(original!=synthetic,axis=2)
        outside=int(np.count_nonzero(changed & ~mask))
        inside=int(np.count_nonzero(changed & mask))
        require(outside==0 and inside>0, f'{name}: invalid pixel changes')
        target=original.astype(np.float32)
        kind=r['defect_type']
        if kind=='low_contrast_spot': target[mask]*=.88
        elif kind=='thin_scratch': target[mask]*=.82
        else: target[mask]+=np.array([8,-12,5],dtype=np.float32)
        require(np.array_equal(np.clip(target,0,255).astype(np.uint8),synthetic), f'{name}: transformation mismatch')
        details.append(dict(filename=name,source_image=r['source_image'],defect_type=kind,mask_pixels=int(mask.sum()),changed_inside=inside,changed_outside=outside))
        if i%30==0: print(f'{i}/180 PASS')
    report=dict(passed=True,normal_sources=180,synthetic_images=180,defect_counts=dict(counts),split_overlap=False,outside_changed_pixels=sum(d['changed_outside'] for d in details),transformation_matches=180,details=details)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('SYNTHETIC DATA AUDIT: PASS - 180 images')
    print('Outside-mask changed pixels: 0')
    print(OUT)

if __name__=='__main__':
    main()

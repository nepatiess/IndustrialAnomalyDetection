from pathlib import Path
import csv
import time
import json
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
from anomalib.models import EfficientAd
from lightning.pytorch import seed_everything

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/controlled_experiment/efficientad_exploratory/smoke/capsules'

class NormalDataset(Dataset):
    def __init__(self, split):
        with (ROOT / 'configs/splits/visa_splits_seed42.csv').open(encoding='utf-8-sig') as f:
            self.paths = sorted(r['image'] for r in csv.DictReader(f) if r['object']=='capsules' and r['split']==split and r['label']=='normal')
        assert len(self.paths)=={'train':433,'val':109}[split]
        self.transform = v2.Compose([v2.Resize((256,256), antialias=True),v2.ToImage(),v2.ToDtype(torch.float32,scale=True)])
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        with Image.open(ROOT/'datasets/VisA'/self.paths[i]) as im:
            return self.transform(im.convert('RGB'))

def main():
    seed_everything(42, workers=True)
    assert torch.cuda.is_available()
    OUT.mkdir(parents=True,exist_ok=True)
    train, val = NormalDataset('train'), NormalDataset('val')
    assert not set(train.paths)&set(val.paths)
    model = EfficientAd(imagenet_dir=ROOT/'datasets/imagenette', model_size='small', pre_processor=False, post_processor=False,evaluator=False,visualizer=False).cuda()
    model.prepare_pretrained_model()
    model.prepare_imagenette_data((256,256))
    model.model.teacher.eval().requires_grad_(False)
    net=model.model
    net.eval()
    with torch.no_grad():
        total=total2=None; n=0
        for x in DataLoader(train,batch_size=1,num_workers=0):
            y=net.teacher(x.cuda()).double()
            a=y.sum((0,2,3)); b=y.square().sum((0,2,3))
            total=a if total is None else total+a
            total2=b if total2 is None else total2+b
            n+=y.shape[0]*y.shape[2]*y.shape[3]
        mean=total/n; std=(total2/n-mean.square()).clamp_min(0).sqrt()
        assert torch.isfinite(std).all() and (std>0).all()
        net.mean_std.update({'mean':mean.float()[None,:,None,None],'std':std.float()[None,:,None,None]})
    net.train(); net.teacher.eval()
    opt=torch.optim.Adam(list(net.student.parameters())+list(net.ae.parameters()),lr=1e-4,weight_decay=1e-5)
    loader=DataLoader(train,batch_size=1,shuffle=True,num_workers=0)
    aux=iter(model.imagenet_loader)
    torch.cuda.reset_peak_memory_stats(); start=time.perf_counter(); records=[]
    for step,x in enumerate(loader,1):
        try: z=next(aux)[0]
        except StopIteration:
            aux=iter(model.imagenet_loader); z=next(aux)[0]
        opt.zero_grad(set_to_none=True)
        losses=net(batch=x.cuda(),batch_imagenet=z.cuda()); loss=sum(losses)
        assert torch.isfinite(loss)
        loss.backward(); opt.step()
        records.append({'step':step,'loss':loss.item()})
        if step%10==0: print(f'Step {step}/100 | loss={loss.item():.6f}',flush=True)
        if step==100: break
    torch.cuda.synchronize(); elapsed=time.perf_counter()-start
    net.eval()
    with torch.no_grad():
        st=[]; ae=[]
        for x in DataLoader(val,batch_size=1,num_workers=0):
            a,b=net.get_maps(x.cuda(),normalize=False); st.append(a.flatten()); ae.append(b.flatten())
        quantiles={}
        for name,maps in [('st',st),('ae',ae)]:
            q=torch.quantile(torch.cat(maps),torch.tensor([.9,.995],device='cuda'))
            assert torch.isfinite(q).all() and q[1]>q[0]
            quantiles['qa_'+name]=q[0]; quantiles['qb_'+name]=q[1]
        net.quantiles.update(quantiles)
        p=net(val[0].unsqueeze(0).cuda())
        assert torch.isfinite(p.pred_score).all() and torch.isfinite(p.anomaly_map).all()
        print('Inference:',p.pred_score.item(),tuple(p.anomaly_map.shape))
    path=OUT/'smoke_model.pt'
    torch.save({'state_dict':net.state_dict(),'category':'capsules','steps':100,'model_size':'small'},path)
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cuda')['state_dict'],strict=True)
    with (OUT/'loss.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['step','loss']); w.writeheader(); w.writerows(records)
    metrics={'steps':len(records),'training_seconds':elapsed,'peak_gpu_mib':torch.cuda.max_memory_allocated()/1024**2,'final_loss':records[-1]['loss']}
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2)); print('EFFICIENTAD SMOKE: PASS')

if __name__=='__main__': main()

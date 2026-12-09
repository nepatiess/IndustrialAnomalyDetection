from pathlib import Path
import argparse, csv, hashlib, json, time
import torch
from torch.utils.data import DataLoader
from anomalib.models import EfficientAd
from lightning.pytorch import seed_everything
from train_efficientad_smoke import NormalDataset, ROOT
from PIL import Image
from torchvision.transforms import v2

OUT = ROOT / 'results/controlled_experiment/efficientad_exploratory/models'
COUNTS = {'capsules': (433,109), 'pcb1': (723,181)}
STEPS = 70000

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

class CategoryDataset(NormalDataset):
    def __init__(self, category, split):
        with (ROOT/'configs/splits/visa_splits_seed42.csv').open(encoding='utf-8-sig') as f:
            self.paths=sorted(r['image'] for r in csv.DictReader(f) if r['object']==category and r['split']==split and r['label']=='normal')
        assert len(self.paths)==COUNTS[category][split=='val']
        assert len(set(self.paths))==len(self.paths)
        self.transform=v2.Compose([v2.Resize((256,256),antialias=True),v2.ToImage(),v2.ToDtype(torch.float32,scale=True)])

def train_category(category, resume):
    seed_everything(42, workers=True)
    out=OUT/category; out.mkdir(parents=True,exist_ok=True)
    final=out/'efficientad_model.pt'; progress=out/'resume.pt'
    assert not final.exists(), f'Final model already exists: {final}'
    assert resume or not progress.exists(), 'Use --resume to continue existing training'
    train,val=CategoryDataset(category,'train'),CategoryDataset(category,'val')
    assert not set(train.paths)&set(val.paths)
    with (ROOT/'configs/splits/visa_splits_seed42.csv').open(encoding='utf-8-sig') as f:
        test={r['image'] for r in csv.DictReader(f) if r['object']==category and r['split']=='test'}
    assert not (set(train.paths)|set(val.paths))&test
    manifest=hashlib.sha256('\n'.join(train.paths).encode()).hexdigest()
    model=EfficientAd(imagenet_dir=ROOT/'datasets/imagenette',model_size='small',pre_processor=False,post_processor=False,evaluator=False,visualizer=False).cuda()
    model.prepare_pretrained_model(); model.prepare_imagenette_data((256,256))
    net=model.model; net.teacher.requires_grad_(False); net.eval()
    opt=torch.optim.Adam(list(net.student.parameters())+list(net.ae.parameters()),lr=1e-4,weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.StepLR(opt,step_size=66500,gamma=.1)
    records=[]; done=0; previous_seconds=0.; previous_peak=0.
    if resume:
        ck=torch.load(progress,map_location='cpu',weights_only=True)
        assert ck['category']==category and ck['manifest']==manifest and ck['target_steps']==STEPS
        net.load_state_dict(ck['state_dict'],strict=True); opt.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler'])
        records=ck['records']; done=ck['step']; previous_seconds=ck['seconds']; previous_peak=ck['peak']; del ck
        print(f'Resuming {category} at step {done}; data order will restart',flush=True)
        seed_everything(42+done,workers=True)
    else:
        with torch.no_grad():
            total=total2=None; n=0
            for x in DataLoader(train,batch_size=1,num_workers=0):
                y=net.teacher(x.cuda()).double(); a=y.sum((0,2,3)); b=y.square().sum((0,2,3))
                total=a if total is None else total+a; total2=b if total2 is None else total2+b
                n+=y.shape[0]*y.shape[2]*y.shape[3]
            mean=total/n; std=(total2/n-mean.square()).clamp_min(0).sqrt()
            assert torch.isfinite(std).all() and (std>0).all()
            net.mean_std.update({'mean':mean.float()[None,:,None,None],'std':std.float()[None,:,None,None]})
    net.train(); net.teacher.eval()
    loader=DataLoader(train,batch_size=1,shuffle=True,num_workers=0)
    it=iter(loader); aux=iter(model.imagenet_loader)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
    def save_progress(step):
        torch.cuda.synchronize()
        tmp=progress.with_suffix('.tmp')
        torch.save({'category':category,'manifest':manifest,'target_steps':STEPS,'step':step,'state_dict':net.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'records':records,'seconds':previous_seconds+time.perf_counter()-start,'peak':max(previous_peak,torch.cuda.max_memory_allocated()/1024**2)},tmp)
        tmp.replace(progress)
    for step in range(done+1,STEPS+1):
        try: x=next(it)
        except StopIteration: it=iter(loader); x=next(it)
        try: z=next(aux)[0]
        except StopIteration: aux=iter(model.imagenet_loader); z=next(aux)[0]
        opt.zero_grad(set_to_none=True)
        losses=net(batch=x.cuda(),batch_imagenet=z.cuda()); loss=sum(losses)
        assert torch.isfinite(loss), f'Nonfinite loss at {step}'
        loss.backward(); opt.step(); scheduler.step()
        records.append({'step':step,'loss':loss.item(),'loss_st':losses[0].item(),'loss_ae':losses[1].item(),'loss_stae':losses[2].item(),'lr':opt.param_groups[0]['lr']})
        if step%500==0: print(f'{category} | {step}/{STEPS} | mean loss={sum(r["loss"] for r in records[-500:])/500:.6f}',flush=True)
        if step%5000==0: save_progress(step)
    torch.cuda.synchronize(); elapsed=previous_seconds+time.perf_counter()-start; peak=max(previous_peak,torch.cuda.max_memory_allocated()/1024**2)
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
        p=net(val[0].unsqueeze(0).cuda()); assert torch.isfinite(p.pred_score).all() and torch.isfinite(p.anomaly_map).all()
        assert tuple(p.anomaly_map.shape)==(1,1,256,256)
    tmp=final.with_suffix('.tmp')
    torch.save({'state_dict':net.state_dict(),'category':category,'model':'efficientad','steps':STEPS,'model_size':'small','seed':42,'image_size':256,'training_manifest_sha256':manifest},tmp)
    net.load_state_dict(torch.load(tmp,weights_only=True,map_location='cpu')['state_dict'],strict=True)
    with (out/'loss.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    tmp.replace(final)
    metrics={'category':category,'steps':len(records),'training_images':len(train),'validation_images':len(val),'training_seconds':elapsed,'peak_gpu_mib':peak,'final_loss':records[-1]['loss'],'checkpoint_sha256':sha(final),'training_manifest_sha256':manifest,'resumed':resume,'seed':42}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2)); print(f'{category}: EFFICIENTAD TRAINING PASS')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--category',choices=COUNTS,required=True); p.add_argument('--resume',action='store_true'); args=p.parse_args()
    assert torch.cuda.is_available(); train_category(args.category,args.resume)

if __name__=='__main__': main()

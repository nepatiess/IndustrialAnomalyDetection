from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
import csv
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2, InterpolationMode
from anomalib.models import Patchcore, Padim

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/controlled_experiment'
VISA_ROOT = ROOT / 'datasets/VisA'
SPLITS_PATH = ROOT / 'configs/splits/visa_splits_seed42.csv'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COUNTS = {'candle': (180,100,100), 'capsules': (109,60,100), 'pcb1': (181,100,100)}

@dataclass(frozen=True)
class ModelConfig:
    category: str
    model: str
    seed: int
    image_size: int
    checkpoint: Path
    bank_size: int = 2048

    @property
    def model_id(self):
        return f'{self.category}/{self.model}/seed{self.seed}'


def get_model_configs():
    configs = []
    for category in COUNTS:
        for seed in (42,123,2026):
            folder = OUT/'models' if seed == 42 else OUT/'seed_stability'/f'seed{seed}'
            for mode in ('baseline','lighting'):
                configs.append(ModelConfig(category,mode,seed,256,folder/category/f'{mode}_memory_bank.pt'))
        configs.append(ModelConfig(category,'padim',42,256,ROOT/'results/models/padim'/category/'padim_model.pt',0))
    for mode in ('brightness','contrast','shadow'):
        configs.append(ModelConfig('candle',mode,42,256,OUT/'models/candle'/f'{mode}_memory_bank.pt'))
    for mode,size,bank in [('bank8192',256,8192),('resolution384',384,2048),('resolution384_patch256',384,2048)]:
        configs.append(ModelConfig('capsules',mode,42,size,OUT/'extra_models'/mode/'capsules/baseline_memory_bank.pt',bank))
    assert len(configs)==len({c.model_id for c in configs})==27
    return configs


def load_model(config):
    checkpoint = torch.load(config.checkpoint,map_location='cpu',weights_only=True)
    assert checkpoint['category']==config.category and checkpoint['image_size']==config.image_size
    if config.model=='padim':
        assert checkpoint['backbone']=='resnet18' and checkpoint['layers']==['layer1','layer2','layer3'] and checkpoint['n_features']==100
        model=Padim(backbone='resnet18',layers=['layer1','layer2','layer3'],pre_trained=False,n_features=100,pre_processor=False,post_processor=False,evaluator=False,visualizer=False)
        model.load_state_dict(checkpoint['state_dict'],strict=True)
    else:
        assert checkpoint['seed']==config.seed and checkpoint['backbone']=='wide_resnet50_2' and checkpoint['layers']==['layer2','layer3']
        expected_mode = 'baseline' if config.model in ('bank8192','resolution384','resolution384_patch256') else config.model
        assert checkpoint['model']==expected_mode and checkpoint['interpolation']=='bilinear'
        bank=checkpoint['memory_bank']
        assert bank.shape==(config.bank_size,1536) and torch.isfinite(bank).all()
        model=Patchcore(backbone='wide_resnet50_2',layers=['layer2','layer3'],pre_trained=True,num_neighbors=9,pre_processor=False,post_processor=False,evaluator=False,visualizer=False)
        model.model.memory_bank=bank
    return model.to(DEVICE).eval()

@lru_cache(maxsize=2)
def transform(size):
    return v2.Compose([v2.Resize((size,size),interpolation=InterpolationMode.BILINEAR,antialias=True),v2.ToImage(),v2.ToDtype(torch.float32,scale=True),v2.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])


def preprocess(image,size):
    return transform(size)(image.convert('RGB')).unsqueeze(0).to(DEVICE)


def predict(model,image_path,image_size=256):
    with Image.open(image_path) as source:
        tensor=preprocess(source,image_size)
    with torch.inference_mode():
        output=model.model(tensor)
    score=float(output.pred_score.item())
    amap=output.anomaly_map.squeeze().detach().cpu().numpy()
    if not np.isfinite(score) or not np.isfinite(amap).all() or amap.ndim!=2:
        raise RuntimeError(f'Invalid prediction: {image_path}')
    return score,amap


def load_mask(mask_path,shape):
    if mask_path is None:
        return np.zeros(shape,dtype=np.uint8)
    with Image.open(mask_path) as source:
        return (np.asarray(source.convert('L').resize((shape[1],shape[0]),Image.Resampling.NEAREST))>0).astype(np.uint8)


def _samples(category,split):
    with SPLITS_PATH.open(encoding='utf-8-sig',newline='') as f:
        rows=sorted((r for r in csv.DictReader(f) if r['object']==category and r['split']==split),key=lambda r:(r['label'],r['image']))
    assert len({r['image'] for r in rows})==len(rows)
    samples=[]
    for r in rows:
        assert r['label'] in ('normal','anomaly')
        label=int(r['label']=='anomaly')
        assert split!='val' or label==0
        path=VISA_ROOT/r['image']
        mask=VISA_ROOT/r['mask'] if label else None
        assert path.is_file() and (mask is None or mask.is_file())
        samples.append(dict(filename=r['image'],image_path=path,mask_path=mask,label=label))
    val,normal,anomaly=COUNTS[category]
    assert len(samples)==(val if split=='val' else normal+anomaly)
    assert sum(s['label'] for s in samples)==(0 if split=='val' else anomaly)
    return samples


def load_validation_samples(category):
    return _samples(category,'val')


def load_test_samples(category):
    return _samples(category,'test')


def get_pcb1_extra_configs():
    return [ModelConfig('pcb1', mode, 42, size, OUT/'extra_models'/mode/'pcb1/baseline_memory_bank.pt', bank)
            for mode, size, bank in [('bank8192',256,8192),('resolution384',384,2048),('resolution384_patch256',384,2048)]]

def get_regional_configs():
    return [
        ModelConfig(
            category='pcb1',
            model='regional',
            seed=42,
            image_size=256,
            checkpoint=(
                OUT / 'regional_exploratory'
                / 'models/pcb1/regional_memory_bank.pt'
            ),
            bank_size=2048
        )
    ]


def get_all_model_configs():
    configs = (
        get_model_configs()
        + get_pcb1_extra_configs()
        + get_regional_configs()
    )

    assert len(configs) == 31
    assert len({c.model_id for c in configs}) == 31

    return configs
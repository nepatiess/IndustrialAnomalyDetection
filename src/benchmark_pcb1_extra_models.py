import gc
import hashlib
import time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from controlled_common import ROOT, OUT, DEVICE, ModelConfig, load_model, load_validation_samples, preprocess

WARMUP, REPEATS = 20, 100

def sync():
    if DEVICE == 'cuda': torch.cuda.synchronize()

def main():
    configs = [ModelConfig('pcb1', name, 42, size, OUT/'extra_models'/name/'pcb1/baseline_memory_bank.pt', bank) for name,size,bank in [('bank8192',256,8192),('resolution384',384,2048),('resolution384_patch256',384,2048)]]
    assert DEVICE == 'cuda', 'CUDA required for comparable benchmark'
    calibration = pd.read_csv(OUT/'pcb1_exploratory/calibration/calibrated_thresholds.csv').set_index('model_id', verify_integrity=True)
    folder = OUT/'pcb1_exploratory/benchmark'; folder.mkdir(parents=True, exist_ok=True)
    rows, timings = [], []
    for c in configs:
        with c.checkpoint.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        assert digest == calibration.loc[c.model_id, 'checkpoint_sha256']
        model = load_model(c)
        sample = load_validation_samples(c.category)[0]
        with Image.open(sample['image_path']) as image:
            tensor = preprocess(image, c.image_size)
        # Count unique underlying tensor storage, including buffers and frozen backbone.
        storages = {}
        for t in list(model.parameters()) + list(model.buffers()):
            storage = t.untyped_storage()
            storages[(str(t.device), storage.data_ptr())] = storage.nbytes()
        mib = 1024**2
        with torch.inference_mode():
            for _ in range(WARMUP):
                output = model.model(tensor)
                del output
            sync()
            if DEVICE == 'cuda':
                torch.cuda.reset_peak_memory_stats()
                resident = torch.cuda.memory_allocated()/mib
            else: resident = None
            times = []
            for i in range(REPEATS):
                sync(); start = time.perf_counter()
                output = model.model(tensor)
                sync(); elapsed = (time.perf_counter()-start)*1000
                times.append(elapsed)
                del output
            peak = torch.cuda.max_memory_allocated()/mib if DEVICE == 'cuda' else None
        base = dict(model_id=c.model_id, category=c.category, model=c.model, seed=c.seed, image_size=c.image_size, checkpoint_sha256=digest, device=DEVICE, gpu=torch.cuda.get_device_name(0) if DEVICE=='cuda' else '', batch_size=1, warmup=WARMUP, repeats=REPEATS, sample=sample['filename'])
        mean = float(np.mean(times))
        rows.append(dict(**base, checkpoint_size_mib=c.checkpoint.stat().st_size/mib, total_tensor_size_mib=sum(storages.values())/mib, mean_inference_ms=mean, std_inference_ms=float(np.std(times,ddof=1)), p95_inference_ms=float(np.percentile(times,95)), fps=1000/mean, resident_gpu_memory_mib=resident, peak_gpu_memory_mib=peak))
        timings.extend(dict(model_id=c.model_id, repeat=i+1, inference_ms=t) for i,t in enumerate(times))
        print(f'{c.model_id}: {mean:.3f} ms | peak GPU {peak} MiB',flush=True)
        del model,tensor
        gc.collect()
        if DEVICE=='cuda': torch.cuda.empty_cache()
    assert len(rows)==3 and len(timings)==300
    pd.DataFrame(rows).to_csv(folder/'benchmark_summary.csv',index=False)
    pd.DataFrame(timings).to_csv(folder/'benchmark_timings.csv',index=False)
    print('PCB1 EXTRA BENCHMARK: PASS - 3 models, 300 timed inferences')

if __name__=='__main__': main()

import gc
import hashlib
import time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from controlled_common import ROOT, OUT, DEVICE, ModelConfig, load_model, load_validation_samples, preprocess

WARMUP, REPEATS = 20, 100
BASE = OUT / 'regional_exploratory'


def sync():
    if DEVICE == 'cuda':
        torch.cuda.synchronize()


def main():
    c = ModelConfig('pcb1', 'regional', 42, 256, BASE / 'models/pcb1/regional_memory_bank.pt', 2048)
    calibration = pd.read_csv(BASE / 'calibration/calibrated_thresholds.csv', float_precision='round_trip').set_index('model_id', verify_integrity=True)
    assert set(calibration.index) == {c.model_id}
    r = calibration.loc[c.model_id]
    with c.checkpoint.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    assert digest == r.checkpoint_sha256
    assert r.checkpoint == c.checkpoint.relative_to(ROOT).as_posix()
    assert r.category == c.category and r.model == c.model and r.seed == c.seed and r.image_size == c.image_size
    assert r.method == 'normal_validation_percentile' and r.percentile == 95 and r.validation_count == 181
    assert np.isfinite(r.threshold)
    print('CHECKPOINT INTEGRITY: PASS', flush=True)
    model = load_model(c)
    sample = load_validation_samples(c.category)[0]
    assert sample['label'] == 0
    with Image.open(sample['image_path']) as image:
        tensor = preprocess(image, c.image_size)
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
        else:
            resident = None
        times = []
        for _ in range(REPEATS):
            sync()
            start = time.perf_counter()
            output = model.model(tensor)
            sync()
            times.append((time.perf_counter()-start)*1000)
            del output
        peak = torch.cuda.max_memory_allocated()/mib if DEVICE == 'cuda' else None
    assert len(times) == REPEATS and np.isfinite(times).all() and min(times) > 0
    mean = float(np.mean(times))
    base = dict(model_id=c.model_id, category=c.category, model=c.model, seed=c.seed, image_size=c.image_size, checkpoint_sha256=digest, device=DEVICE, gpu=torch.cuda.get_device_name(0) if DEVICE=='cuda' else '', batch_size=1, warmup=WARMUP, repeats=REPEATS, sample=sample['filename'])
    row = dict(**base, checkpoint_size_mib=c.checkpoint.stat().st_size/mib, total_tensor_size_mib=sum(storages.values())/mib, mean_inference_ms=mean, std_inference_ms=float(np.std(times,ddof=1)), p95_inference_ms=float(np.percentile(times,95)), fps=1000/mean, resident_gpu_memory_mib=resident, peak_gpu_memory_mib=peak)
    timings = [dict(model_id=c.model_id, repeat=i+1, inference_ms=t) for i,t in enumerate(times)]
    folder = BASE / 'benchmark'
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(folder/'benchmark_summary.csv', index=False)
    pd.DataFrame(timings).to_csv(folder/'benchmark_timings.csv', index=False)
    print(pd.DataFrame([row]).T.to_string(header=False))
    del model, tensor
    gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    print('REGIONAL BENCHMARK: PASS - 1 model, 100 timed inferences')
    print(folder)


if __name__ == '__main__':
    main()

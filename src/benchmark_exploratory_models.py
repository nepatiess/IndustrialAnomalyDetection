import gc
import time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from controlled_common import OUT, DEVICE, load_validation_samples, preprocess
from evaluate_efficientad_severity import load_efficient, transform, BASE as EFFICIENT
from calibrate_tiled_patchcore import load_tiled, BASE as TILED
from inspect_tiled_images import extract_tiles

WARMUP, REPEATS = 20, 100

def main():
    assert DEVICE == 'cuda', 'Use the same CUDA device as the original benchmark'
    test = pd.read_csv(OUT/'exploratory_real_test/test_summary.csv').set_index('model_id', verify_integrity=True)
    rows, timings = [], []
    for category, name in [('capsules','efficientad10000'), ('capsules','tiled'), ('pcb1','tiled')]:
        mid = f'{category}/{name}/seed42'
        sample = load_validation_samples(category)[0]
        with Image.open(sample['image_path']) as im:
            image = im.convert('RGB')
        if name == 'tiled':
            model, meta = load_tiled(category)
            net = model.model
            _, tiles = extract_tiles(image)
            tensors = [preprocess(tile, 256) for tile in tiles]
            path = TILED/'models'/category/'tiled_memory_bank.pt'
        else:
            model, meta = load_efficient(category)
            net = model
            tensors = [transform(image).unsqueeze(0).to(DEVICE)]
            path = EFFICIENT/category/'efficientad_model.pt'
        assert meta['checkpoint_sha256'] == test.loc[mid,'checkpoint_sha256']
        storages = {}
        for t in list(model.parameters()) + list(model.buffers()):
            storage = t.untyped_storage()
            storages[(str(t.device),storage.data_ptr())] = storage.nbytes()
        def forward_image():
            for x in tensors:
                output = net(x)
                del output
        mib = 1024**2
        with torch.inference_mode():
            for _ in range(WARMUP):
                forward_image()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            resident = torch.cuda.memory_allocated()/mib
            times = []
            for _ in range(REPEATS):
                torch.cuda.synchronize()
                start = time.perf_counter()
                forward_image()
                torch.cuda.synchronize()
                times.append((time.perf_counter()-start)*1000)
            peak = torch.cuda.max_memory_allocated()/mib
        mean = float(np.mean(times))
        rows.append(dict(model_id=mid,category=category,model=name,seed=42,image_size=256,checkpoint_sha256=meta['checkpoint_sha256'],device=DEVICE,gpu=torch.cuda.get_device_name(0),batch_size=1,warmup=WARMUP,repeats=REPEATS,forward_passes_per_image=len(tensors),timing_scope='model_forward_only_excludes_preprocessing_and_tile_merge',checkpoint_size_mib=path.stat().st_size/mib,total_tensor_size_mib=sum(storages.values())/mib,mean_inference_ms=mean,std_inference_ms=float(np.std(times,ddof=1)),p95_inference_ms=float(np.percentile(times,95)),fps=1000/mean,resident_gpu_memory_mib=resident,peak_gpu_memory_mib=peak))
        timings.extend(dict(model_id=mid,repeat=i+1,inference_ms=t) for i,t in enumerate(times))
        print(f'{mid}: {mean:.3f} ms | peak GPU {peak:.2f} MiB',flush=True)
        del forward_image, net, model, tensors, t, storage
        gc.collect(); torch.cuda.empty_cache()
    assert len(rows)==3 and len(timings)==300
    dest=OUT/'exploratory_real_test'/'benchmark'; dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/'benchmark_summary.csv',index=False)
    pd.DataFrame(timings).to_csv(dest/'benchmark_timings.csv',index=False)
    print('EXPLORATORY BENCHMARK: PASS - 3 models, 300 timed inferences')

if __name__=='__main__':
    main()

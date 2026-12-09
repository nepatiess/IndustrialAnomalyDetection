from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/controlled_experiment/final'
test = pd.read_csv(OUT / 'final_test_summary.csv')
bench = pd.read_csv(OUT / 'final_benchmark_summary.csv')
assert len(test) == len(bench) == 34
assert test.model_id.is_unique and bench.model_id.is_unique
assert set(test.model_id) == set(bench.model_id)
metrics = ['image_auroc','pixel_auroc','precision','recall','f1','fpr']
costs = ['mean_inference_ms','p95_inference_ms','peak_gpu_memory_mib','checkpoint_size_mib','fps']
assert test[metrics].notna().all().all()
assert bench[costs].notna().all().all()
merged = test.merge(bench[['model_id']+costs], on='model_id', validate='one_to_one')
figdir = OUT / 'figures'
figdir.mkdir(exist_ok=True)
for category in ['candle','capsules','pcb1']:
    df = merged[merged.category == category].copy().sort_values('model_id')
    labels = df.model_id.str.split('/').str[1:].str.join(' / ')
    for name, cols, title, unit in [
        ('auroc',['image_auroc','pixel_auroc'],'Image and pixel AUROC','AUROC'),
        ('classification',['precision','recall','f1','fpr'],'Classification metrics','Rate'),
        ('latency',['mean_inference_ms','p95_inference_ms'],'Inference latency','ms'),
        ('memory',['peak_gpu_memory_mib','checkpoint_size_mib'],'Memory and checkpoint size','MiB')]:
        plot = df[cols].copy()
        plot.index = labels
        ax = plot.plot.barh(figsize=(11, max(5,len(df)*0.65)))
        ax.set_title(f'{category} - {title}')
        ax.set_xlabel(unit)
        ax.set_ylabel('Model / seed')
        if unit in ('AUROC','Rate'): ax.set_xlim(0,1)
        ax.grid(axis='x',alpha=.2)
        ax.figure.tight_layout()
        ax.figure.savefig(figdir / f'{category}_{name}.png',dpi=180)
        plt.close(ax.figure)
merged.to_csv(OUT / 'final_combined_summary.csv',index=False)
print('FINAL FIGURES: PASS - 34 models, 12 figures')

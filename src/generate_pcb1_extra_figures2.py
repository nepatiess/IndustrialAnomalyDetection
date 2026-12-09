from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/controlled_experiment'
EXTRA = OUT / 'pcb1_exploratory'
REGIONAL = OUT / 'regional_exploratory'
ORDER = ['baseline','lighting','padim','bank8192','resolution384','resolution384_patch256','regional']
LABELS = ['Temel','Ayd\u0131nlatmal\u0131','PaDiM','Bank8192','Res384','Res384 P256','Regional']
COLORS = ['#52769a']*3 + ['#c28b4c']*3 + ['#348675']


def read_group(main, extra, regional):
    a = pd.read_csv(OUT / main)
    a = a[(a.category == 'pcb1') & (a.seed == 42) & a.model.isin(ORDER[:3])]
    b = pd.read_csv(EXTRA / extra)
    c = pd.read_csv(REGIONAL / regional)
    for frame, expected in [(a, ORDER[:3]), (b, ORDER[3:6]), (c, ORDER[6:])]:
        assert len(frame) == len(expected) and set(frame.model) == set(expected)
        assert (frame.category == 'pcb1').all() and (frame.seed == 42).all()
        assert frame.model_id.is_unique
    return pd.concat([a,b,c], ignore_index=True).set_index('model', verify_integrity=True).loc[ORDER].reset_index()


def main():
    t = read_group('test/controlled_test_summary.csv','test/pcb1_extra_test_summary.csv','test/regional_test_summary.csv')
    b = read_group('benchmark/benchmark_summary.csv','benchmark/benchmark_summary.csv','benchmark/benchmark_summary.csv')
    assert t.model_id.tolist() == b.model_id.tolist()
    assert t.checkpoint_sha256.tolist() == b.checkpoint_sha256.tolist()
    assert t.image_size.tolist() == b.image_size.tolist()
    assert (t.sample_count == 200).all() and (t.pixel_grid == 256).all()
    assert ((t.tn+t.fp)==100).all() and ((t.tp+t.fn)==100).all()
    assert b.device.nunique() == b.gpu.nunique() == b['sample'].nunique() == 1
    assert (b.warmup == 20).all() and (b.repeats == 100).all() and (b.batch_size == 1).all()
    cols = ['mean_inference_ms','p95_inference_ms','fps','peak_gpu_memory_mib','checkpoint_size_mib']
    d = t.merge(b[['model_id']+cols], on='model_id', validate='one_to_one')
    folder = EXTRA/'figures'; folder.mkdir(parents=True,exist_ok=True)
    d.to_csv(folder/'pcb1_comparison.csv',index=False)

    def save(fig,name):
        fig.suptitle('PCB1 \u2014 Ke\u015fifsel kar\u015f\u0131la\u015ft\u0131rma (seed 42)',fontsize=13)
        fig.tight_layout(rect=(0,0,1,.94))
        fig.savefig(folder/name,dpi=180,bbox_inches='tight')
        plt.close(fig)

    def panels(metrics,titles,name,percent=False):
        fig,axes=plt.subplots(1,len(metrics),figsize=(4.2*len(metrics),5),squeeze=False)
        for ax,col,title in zip(axes[0],metrics,titles):
            v=d[col].to_numpy(dtype=float)*(100 if percent else 1)
            assert np.isfinite(v).all()
            bars=ax.barh(LABELS,v,color=COLORS)
            ax.invert_yaxis(); ax.set_title(title)
            ax.set_xlim(0,max(v.max()*1.25,100 if percent else 1))
            ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
            ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True)
        save(fig,name)

    panels(['image_auroc','pixel_auroc'],['Image AUROC (%)','Pixel AUROC (%)'],'01_auroc.png',True)
    panels(['precision','recall','f1','fpr'],['Precision (%)','Recall (%)','F1 (%)','FPR (%)'],'02_classification.png',True)
    panels(['mean_inference_ms','peak_gpu_memory_mib','checkpoint_size_mib'],['\u00c7\u0131kar\u0131m (ms)','GPU bellek (MiB)','Checkpoint (MiB)'],'03_cost.png')

    def scatter(x,y,xlabel,ylabel,name,scale_x=1,scale_y=100,offsets=None):
        fig,ax=plt.subplots(figsize=(9,5.5))
        for i,r in d.iterrows():
            point=(r[x]*scale_x,r[y]*scale_y)
            ax.scatter(*point,color=COLORS[i],s=75,edgecolors='white',linewidths=.6)
            offset=offsets[i] if offsets else (7,7)
            ax.annotate(LABELS[i],point,xytext=offset,textcoords='offset points',fontsize=9)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.grid(alpha=.2); ax.margins(x=.25,y=.25)
        save(fig,name)

    scatter('mean_inference_ms','image_auroc','Ortalama \u00e7\u0131kar\u0131m (ms)','Image AUROC (%)','04_tradeoff.png',offsets=[(7,8),(7,-14),(7,8),(7,8),(7,-14),(7,8),(7,8)])
    scatter('fpr','recall','Yanl\u0131\u015f alarm oran\u0131 (%)','Recall (%)','05_recall_fpr.png',scale_x=100,offsets=[(7,9),(7,-13),(7,-12),(7,7),(7,7),(7,7),(7,7)])
    print('PCB1 EXTRA FIGURES: PASS - 7 models, 5 figures')
    print(folder)

if __name__ == '__main__':
    main()

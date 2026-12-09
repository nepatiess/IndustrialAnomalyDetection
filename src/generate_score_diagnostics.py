from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/controlled_experiment'
DEST = OUT / 'score_diagnostics'

def main():
    a = pd.read_csv(OUT / 'test/controlled_test_predictions.csv')
    b = pd.read_csv(OUT / 'pcb1_exploratory/test/pcb1_extra_test_predictions.csv')
    df = pd.concat([a,b], ignore_index=True)
    df = df[df.seed == 42]
    assert df.model_id.nunique() == 18
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    for category in ('candle','capsules','pcb1'):
        subset = df[df.category == category]
        for kind in ('roc','pr'):
            fig, ax = plt.subplots(figsize=(9,6))
            for model_id, g in subset.groupby('model_id', sort=False):
                y = g.label.to_numpy(); s = g.anomaly_score.to_numpy()
                assert np.isfinite(s).all() and set(y)=={0,1}
                assert g.filename.is_unique and g.threshold.nunique()==1
                assert len(g)==(160 if category=='capsules' else 200)
                pred = s >= g.threshold.iloc[0]
                tp = int((pred & (y==1)).sum()); fp = int((pred & (y==0)).sum())
                recall = tp / (y==1).sum(); fpr = fp / (y==0).sum()
                precision = tp/(tp+fp) if tp+fp else 0
                name = g.model.iloc[0]
                auc = roc_auc_score(y,s); ap = average_precision_score(y,s)
                if kind=='roc':
                    x,z,_ = roc_curve(y,s); point=(fpr,recall); metric=auc
                    rows.append(dict(model_id=model_id, image_auroc=auc, average_precision=ap, threshold=g.threshold.iloc[0], recall=recall, fpr=fpr, precision=precision))
                else:
                    z,x,_ = precision_recall_curve(y,s); point=(recall,precision); metric=ap
                line, = ax.plot(x,z,label=f'{name} ({metric:.3f})')
                ax.scatter(*point,color=line.get_color(),edgecolors='black',s=45,zorder=5)
            if kind=='roc':
                ax.plot([0,1],[0,1],'--',color='gray',label='Random')
                ax.set(xlabel='False positive rate',ylabel='True positive rate')
            else:
                prevalence = subset.groupby('model_id').label.mean().iloc[0]
                ax.axhline(prevalence,linestyle='--',color='gray',label='Positive prevalence')
                ax.set(xlabel='Recall',ylabel='Precision')
            ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),title=f'{category.upper()} | {kind.upper()} | seed 42')
            ax.grid(alpha=.2); ax.legend(fontsize=8,loc='best')
            fig.text(.5,.015,'Markers: existing calibrated thresholds. Test diagnostics only; not threshold selection.',ha='center',fontsize=9)
            fig.tight_layout(rect=(0,.04,1,1)); fig.savefig(DEST/f'{category}_{kind}.png',dpi=180); plt.close(fig)
    assert len(rows)==18
    pd.DataFrame(rows).to_csv(DEST/'operating_points.csv',index=False)
    print('SCORE DIAGNOSTICS: PASS - 18 models, 6 figures')
    print(DEST)

if __name__=='__main__': main()

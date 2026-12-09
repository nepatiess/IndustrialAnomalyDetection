from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/controlled_experiment/robustness'
METRICS=['image_auroc','pixel_auroc','average_precision','accuracy','precision','recall','f1','balanced_accuracy','fpr']

def main():
    d=pd.read_csv(OUT/'controlled_robustness_summary.csv')
    assert len(d)==273 and not d.duplicated(['category','model','seed','condition']).any()
    assert np.isfinite(d[METRICS].to_numpy()).all()
    assert set(d.category)=={'candle','capsules','pcb1'}
    assert d.groupby('model_id').size().eq(13).all() and d.model_id.nunique()==21
    assert d.sample_count.sum()==50960
    assert d.groupby(['category','model','condition']).size().eq(d.groupby(['category','model','condition']).size().index.get_level_values('model').map({'baseline':3,'lighting':3,'padim':1})).all()
    d['group']=np.where(d.condition.eq('original'),'original',d.condition_group)
    keys=['category','model','condition','group']
    def stats(frame,keys):
        g=frame.groupby(keys)[METRICS].agg(['mean','std'])
        g.columns=['_'.join(c) for c in g.columns]
        return g.reset_index()
    stats(d,keys).to_csv(OUT/'condition_seed_summary.csv',index=False)
    # Average conditions within each seed first; std reflects training seeds, not conditions.
    per_seed=d.groupby(['category','model','seed','group'],as_index=False)[METRICS].mean()
    grouped=stats(per_seed,['category','model','group'])
    grouped.to_csv(OUT/'group_seed_summary.csv',index=False)
    macro=per_seed.groupby(['model','seed','group'],as_index=False)[METRICS].mean()
    overall=stats(macro,['model','group'])
    overall.to_csv(OUT/'macro_robustness_summary.csv',index=False)
    idx=['category','seed','condition','group']
    b=d[d.model.eq('baseline')].set_index(idx)[METRICS]
    l=d[d.model.eq('lighting')].set_index(idx)[METRICS]
    assert b.index.is_unique and l.index.is_unique and set(b.index)==set(l.index)
    delta=(l-b).reset_index(); assert len(delta)==117
    delta.to_csv(OUT/'paired_robustness_deltas.csv',index=False)
    stats(delta,['category','condition','group']).to_csv(OUT/'condition_delta_summary.csv',index=False)
    # Change relative to each model's own clean reference.
    clean=d[d.condition.eq('original')].set_index('model_id')[METRICS]
    change=d[['model_id','category','model','seed','condition','group']].copy()
    change[METRICS]=d[METRICS].to_numpy()-clean.loc[d.model_id].to_numpy()
    change.to_csv(OUT/'change_from_original.csv',index=False)
    cols=['model','group','image_auroc_mean','pixel_auroc_mean','recall_mean','f1_mean','balanced_accuracy_mean','fpr_mean']
    print(overall[cols].to_string(index=False))
    print('\nLocal shadow:')
    print(stats(d[d.condition.eq('local_shadow')],['category','model'])[['category','model','image_auroc_mean','fpr_mean']].to_string(index=False))
    print('ROBUSTNESS SUMMARY: PASS - 273 combinations, 117 paired comparisons')

if __name__=='__main__': main()

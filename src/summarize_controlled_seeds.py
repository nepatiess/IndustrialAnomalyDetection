from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/controlled_experiment'
METRICS = ['image_auroc','pixel_auroc','average_precision','accuracy','precision','recall','f1','balanced_accuracy','fpr']

def main():
    df = pd.read_csv(OUT/'test/controlled_test_summary.csv')
    assert len(df)==27 and df.model_id.is_unique
    main = df[df.model.isin(['baseline','lighting'])].copy()
    assert len(main)==18 and not main.duplicated(['category','model','seed']).any()
    assert np.isfinite(main[METRICS].to_numpy()).all()
    rows=[]; pairs=[]
    for category in ['candle','capsules','pcb1']:
        subset=main[main.category==category]
        for model in ['baseline','lighting']:
            g=subset[subset.model==model].set_index('seed').sort_index()
            assert list(g.index)==[42,123,2026]
            row=dict(category=category,model=model,n_seeds=3)
            for m in METRICS:
                row[m+'_mean']=g[m].mean(); row[m+'_std']=g[m].std(ddof=1)
            rows.append(row)
        a=subset[subset.model=='baseline'].set_index('seed').sort_index()
        b=subset[subset.model=='lighting'].set_index('seed').sort_index()
        for seed in a.index:
            pairs.append(dict(category=category,seed=seed,**{m+'_delta':b.loc[seed,m]-a.loc[seed,m] for m in METRICS}))
    summary=pd.DataFrame(rows); paired=pd.DataFrame(pairs)
    delta=paired.groupby('category')[[m+'_delta' for m in METRICS]].agg(['mean','std'])
    delta.columns=['_'.join(c) for c in delta.columns]
    folder=OUT/'seed_stability'; folder.mkdir(parents=True,exist_ok=True)
    summary.to_csv(folder/'seed_summary.csv',index=False)
    paired.to_csv(folder/'paired_seed_deltas.csv',index=False)
    delta.to_csv(folder/'seed_delta_summary.csv')
    print(summary[['category','model','image_auroc_mean','image_auroc_std','pixel_auroc_mean','pixel_auroc_std','f1_mean','f1_std','fpr_mean','fpr_std']].to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    print('\nLighting minus baseline:')
    print(delta[['image_auroc_delta_mean','pixel_auroc_delta_mean','f1_delta_mean','fpr_delta_mean']].to_string(float_format=lambda x:f'{x:.6f}'))
    print('SEED SUMMARY: PASS - 18 models, 6 groups, 9 paired comparisons')

if __name__=='__main__': main()

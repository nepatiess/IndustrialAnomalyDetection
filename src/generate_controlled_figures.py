from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/controlled_experiment'
OUT=BASE/'figures'
CATS=['candle','capsules','pcb1']
MODELS=['baseline','lighting','padim']
COLORS={'baseline':'#386CB0','lighting':'#D97706','padim':'#168579'}
NAMES={'baseline':'Baseline','lighting':'Lighting','padim':'PaDiM','candle':'Candle','capsules':'Capsules','pcb1':'PCB1'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'axes.axisbelow':True,'grid.alpha':.2})
def read(path,n=None):
    d=pd.read_csv(BASE/path)
    if n is not None and len(d)!=n: raise ValueError(f'{path}: expected {n}, got {len(d)}')
    return d

def save(fig,name):
    fig.tight_layout(); fig.savefig(OUT/f'{name}.png',dpi=300,bbox_inches='tight'); plt.close(fig); print(name)

def bars(ax,d,metric,title,groups=CATS,group='category',models=MODELS,std=None,unit=False):
    x=np.arange(len(groups)); w=.8/len(models)
    for i,m in enumerate(models):
        s=d[d.model==m].set_index(group).reindex(groups)
        v=s[metric].to_numpy(float); assert np.isfinite(v).all(),(metric,m,groups)
        e=None if std is None or m == "padim" else s[std].to_numpy(float)
        ax.bar(x+(i-(len(models)-1)/2)*w,v,w,label=NAMES.get(m,m),color=COLORS.get(m),yerr=e,capsize=3)
    ax.set_xticks(x,[NAMES.get(g,g) for g in groups]); ax.set_title(title); ax.legend(fontsize=8,loc='lower right')
    if unit: ax.set_ylim(0,1.08)
    ax.set_ylabel(metric.replace('_mean','').replace('_',' '))

def main():
    t=read('test/controlled_test_summary.csv',27); b=read('benchmark/benchmark_summary.csv',27)
    s=read('seed_stability/seed_summary.csv',6); a=read('validation/ablation_validation_summary.csv',20)
    r=read('robustness/condition_seed_summary.csv',117); macro=read('robustness/macro_robustness_summary.csv',9)
    f=read('failure_analysis/model_failure_details.csv',72); cases=read('failure_analysis/selected_cases.csv',24)
    assert cases[['manual_observation','possible_cause','proposed_solution']].fillna('').apply(lambda c:c.str.strip().ne('').all()).all()
    assert f.result.isin(['FN','FP']).sum()==56
    assert not t.model_id.duplicated().any() and not b.model_id.duplicated().any()
    assert t.set_index('model_id').checkpoint_sha256.sort_index().equals(b.set_index('model_id').checkpoint_sha256.sort_index())
    main=t[(t.seed==42)&t.model.isin(MODELS)]; bench=b[(b.seed==42)&b.model.isin(MODELS)]
    assert len(main)==len(bench)==9
    split=pd.read_csv(ROOT/'configs/splits/visa_splits_seed42.csv'); assert len(split)==2906
    OUT.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,4)); split.groupby(['object','split','label']).size().unstack(['split','label'],fill_value=0).reindex(CATS).plot.bar(ax=ax,rot=0); ax.set_title('VisA veri kümesi dağılımı'); ax.set_ylabel('Görüntü sayısı'); save(fig,'01_dataset_distribution')
    for num,metric,title in [(2,'image_auroc','Görüntü düzeyinde AUROC'),(3,'pixel_auroc','Piksel düzeyinde AUROC')]:
        fig,ax=plt.subplots(figsize=(8,4)); bars(ax,main,metric,title+' (seed 42)',unit=True); save(fig,f'{num:02}_{metric}')
    fig,axs=plt.subplots(1,3,figsize=(15,4));
    for ax,m in zip(axs,['precision','recall','f1']): bars(ax,main,m,m.capitalize(),unit=True)
    fig.suptitle('Resmî test — seed 42'); save(fig,'04_classification_metrics')
    fig,axs=plt.subplots(3,3,figsize=(10,9));
    for i,c in enumerate(CATS):
        for j,m in enumerate(MODELS):
            row=main[(main.category==c)&(main.model==m)].iloc[0]; mat=np.array([[row.tn,row.fp],[row.fn,row.tp]]); ax=axs[i,j]; ax.imshow(mat,cmap='Blues',vmin=0,vmax=100); ax.grid(False)
            for y in range(2):
                for x in range(2): ax.text(x,y,str(int(mat[y,x])),ha='center',va='center',color='white' if mat[y,x]>55 else 'black')
            ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Normal','Kusurlu'],yticklabels=['Normal','Kusurlu'],title=f'{NAMES[c]} / {NAMES[m]}',xlabel='Tahmin',ylabel='Gerçek')
    fig.suptitle('Resmî test — seed 42'); save(fig,'05_confusion_matrices')
    fig,axs=plt.subplots(2,2,figsize=(12,8));
    for ax,m in zip(axs.flat,['image_auroc','pixel_auroc','f1','fpr']): bars(ax,s,m+'_mean',m,models=MODELS[:2],std=m+'_std',unit=True)
    fig.suptitle('Üç seed: ortalama ± örneklem standart sapması'); save(fig,'06_seed_stability')
    fig,axs=plt.subplots(1,2,figsize=(14,5));
    for ax,m in zip(axs,['image_auroc','pixel_auroc']):
        p=a.pivot(index='defect_type',columns='model',values=m).dropna(how='all'); p.plot.bar(ax=ax,rot=15,color=[COLORS.get(k, {'brightness':'#9467bd','contrast':'#2ca02c','shadow':'#8c564b'}.get(k)) for k in p.columns]); ax.set_title('Görüntü AUROC' if m=='image_auroc' else 'Piksel AUROC (yalnızca tüm kusurlar)'); ax.set_ylim(0,1.08); ax.set_xlabel('Sentetik doğrulama kusuru'); ax.legend(loc='lower right',fontsize=8)
    save(fig,'07_ablation')
    for num,g in [(8,'known'),(9,'unseen')]:
        d=r[r.group==g]; conditions=list(dict.fromkeys(d.condition)); fig,axs=plt.subplots(3,2,figsize=(16,12));
        for i,c in enumerate(CATS):
            for j,m in enumerate(['image_auroc','pixel_auroc']):
                ax=axs[i,j]; bars(ax,d[d.category==c],m+'_mean',f'{NAMES[c]} / {m}',groups=conditions,group='condition',unit=True); ax.tick_params(axis='x',labelrotation=25)
        fig.suptitle('PatchCore: 3 seed ortalaması; PaDiM: tek seed'); save(fig,f'{num:02}_robustness_{g}')
    fig,ax=plt.subplots(figsize=(9,4)); bars(ax,macro,'fpr_mean','Aydınlatma koşullarında yanlış alarm oranı',groups=['original','known','unseen'],group='group',unit=True); save(fig,'10_robustness_fpr')
    d=r[r.condition=='local_shadow']; fig,axs=plt.subplots(1,2,figsize=(12,4));
    for ax,m in zip(axs,['image_auroc','fpr']): bars(ax,d,m+'_mean',f'Yerel gölge / {m}',std=m+'_std',unit=True)
    fig.suptitle('PatchCore: 3 seed, ortalama ± SS; PaDiM: tek seed'); save(fig,'11_local_shadow')
    for num,m,title in [(12,'mean_inference_ms','Ortalama inference süresi (ms)'),(13,'peak_gpu_memory_mib','Tepe GPU belleği (MiB)')]:
        fig,ax=plt.subplots(figsize=(8,4)); bars(ax,bench,m,title); save(fig,f'{num:02}_{m}')
    fig,axs=plt.subplots(1,2,figsize=(12,4));
    for ax,m in zip(axs,['checkpoint_size_mib','total_tensor_size_mib']): bars(ax,bench,m,m+' (MiB)')
    save(fig,'14_model_sizes')
    extra=['baseline','bank8192','resolution384','resolution384_patch256']; d=t[(t.category=='capsules')&(t.seed==42)&t.model.isin(extra)].merge(b[['model_id','mean_inference_ms']],on='model_id',validate='one_to_one'); assert len(d)==4
    fig,ax=plt.subplots(figsize=(9,5)); ax.scatter(d.mean_inference_ms,d.f1,s=55)
    for row in d.itertuples(): ax.annotate(row.model,(row.mean_inference_ms,row.f1),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
    ax.margins(x=.25,y=.25); ax.set(xlabel='Inference (ms)',ylabel='F1',title='Capsules: keşifsel başarı–maliyet karşılaştırması'); save(fig,'15_capsules_tradeoff')
    fig,ax=plt.subplots(figsize=(8,4)); f[f.result.isin(['FN','FP'])].groupby(['model','result']).size().unstack(fill_value=0).reindex(MODELS).plot.bar(ax=ax,rot=0); ax.set(title='Seçilmiş 24 örnekte hata dağılımı (temsili değil)',ylabel='Hatalı tahmin sayısı'); save(fig,'16_failure_distribution')
    print('FIGURES: PASS - 16 figures generated')

if __name__=='__main__': main()

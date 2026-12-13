import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'results/improvement_experiment'
FINAL = BASE / 'final_validation'
OUT = ROOT / 'results/controlled_experiment'
for folder in (ROOT / 'src', ROOT / 'src/improvement'):
    sys.path.insert(0, str(folder))

CATS = {'candle': 'Mum (Candle)', 'capsules': 'Kapsül (Capsules)', 'pcb1': 'Devre Kartı (PCB1)'}
NAMES = {'baseline': 'PatchCore — Temel', 'DINOv2': 'DINOv2 PatchCore', 'L23': 'Pooled WRN50 L2+L3', 'L2': 'Pooled WRN50 L2', 'cutpaste_v1': 'CutPaste V1', 'imagenet_control': 'Regional ImageNet'}
RECOMMENDED = {'candle': 'candle/dinov2_patchcore/seed42', 'capsules': 'capsules/resnet18_cutpaste_v1/seed42', 'pcb1': 'pcb1/baseline_pooled_L2/seed42'}
METRICS = {'image_auroc': 'Görüntü AUROC', 'recall': 'Duyarlılık', 'precision': 'Kesinlik', 'f1': 'F1', 'pixel_auroc': 'Piksel AUROC', 'fpr': 'Yanlış pozitif oranı', 'image_ap': 'Görüntü AP', 'pixel_ap': 'Piksel AP', 'aupro_30': 'AUPRO'}
st.set_page_config(page_title='Endüstriyel Anomali Tespiti', layout='wide')
st.markdown('''<style>.block-container{padding-top:2rem;max-width:1250px} div[data-testid="stMetric"]{border:1px solid #64748b55;border-radius:12px;padding:16px} .stButton button{min-height:42px;border-radius:8px}</style>''', unsafe_allow_html=True)

def read(path):
    return pd.read_csv(path, float_precision='round_trip')

def label(mid):
    row = frozen.loc[mid]
    return NAMES[row.configuration] + (' · Önerilen' if mid in RECOMMENDED.values() else '')

def upload(key):
    file = st.file_uploader('Ürün görüntüsü', type=['jpg','jpeg','png'], key=key)
    if file is not None:
        try:
            with Image.open(file) as im:
                return im.convert('RGB')
        except Exception as exc:
            st.error(f'Görüntü okunamadı: {exc}')
    return None

def predict(image, mid):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Nihai modeller için CUDA gereklidir.')
    import run_final_validation as validation
    spec = frozen.loc[mid].to_dict()
    spec['model_id'] = mid
    checkpoints = validation.l.discover_checkpoints() if spec['family'] == 'layer' else {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'input.png'
        image.save(path)
        records, maps, _ = validation.evaluate(spec, [dict(filename='input.png', image_path=path, mask_path=None, label=0)], checkpoints)
    result = records[0]
    amap = np.asarray(maps[0])
    if amap.ndim != 2 or not np.isfinite(amap).all() or not np.isfinite(result['score']):
        raise ValueError('Geçersiz tahmin çıktısı.')
    return dict(model=label(mid), score=float(result['score']), threshold=float(spec['threshold']), elapsed=float(result['inference_ms']), decision='Anomalili' if result['prediction'] else 'Normal', amap=amap)

def show_result(image, result):
    for col, (name, value) in zip(st.columns(4), [('Karar', result['decision']), ('Anomali skoru', f"{result['score']:.4f}"), ('Sabit eşik', f"{result['threshold']:.4f}"), ('İşlem süresi', f"{result['elapsed']:.2f} ms")]):
        col.metric(name, value)
    left, right = st.columns(2)
    left.image(image, caption='Orijinal görüntü', width='stretch')
    fig, ax = plt.subplots(figsize=(5, 4))
    heat = ax.imshow(result['amap'], cmap='jet')
    ax.axis('off')
    fig.colorbar(heat, ax=ax, fraction=.046)
    right.pyplot(fig)
    plt.close(fig)
    with st.expander('Isı haritası bindirmesi'):
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(image.resize((result['amap'].shape[1], result['amap'].shape[0])))
        ax.imshow(result['amap'], cmap='jet', alpha=.45)
        ax.axis('off')
        st.pyplot(fig)
        plt.close(fig)
    st.caption('Skor olasılık değildir. Isı haritası kesin kusur maskesi değildir.')

def table(df):
    df = df.copy()
    if 'model_id' in df:
        df['model_id'] = df.model_id.map(label)
    for key in METRICS:
        if key in df:
            df[key] = (df[key]*100).round(2)
    cols = ['model_id','images',*METRICS,'mean_ms','tp','fp','fn','tn']
    st.dataframe(df[[c for c in cols if c in df]].rename(columns={**METRICS,'model_id':'Model','images':'Görüntü','mean_ms':'Ortalama süre (ms)'}), hide_index=True, width='stretch')
    st.caption('Oran metrikleri yüzde olarak gösterilir.')

st.title('Endüstriyel Anomali Tespiti')
st.caption('VisA · Görsel kalite kontrol ve kusur lokalizasyonu')
try:
    frozen = read(FINAL/'frozen_candidates.csv').set_index('model_id', verify_integrity=True)
    final = read(FINAL/'final_summary.csv')
    real = final[final.split == 'official_test_exploratory'].copy()
    if len(frozen)!=9 or len(final)!=18 or final.duplicated(['model_id','split']).any() or set(real.model_id)!=set(frozen.index) or len(real)!=9:
        raise ValueError('Nihai model kayıtları eksik veya tutarsız.')
    for row in final.itertuples():
        spec = frozen.loc[row.model_id]
        if row.method != spec.method or not np.isclose(row.threshold, spec.threshold, rtol=0, atol=1e-12):
            raise ValueError(f'Eşik veya yöntem uyuşmazlığı: {row.model_id}')
except Exception as exc:
    st.error(f'Nihai sonuçlar yüklenemedi: {exc}')
    st.stop()
for col, (name,value) in zip(st.columns(3), [('Kategori',3),('Seçili model',9),('Benzersiz test görüntüsü',560)]):
    col.metric(name,value)

a,b,c,d = st.tabs(['Anomali Tespiti','Model Karşılaştırması','Deneysel Analiz','Proje Bilgileri'])
with a:
    left,right = st.columns(2)
    cat = left.selectbox('Kategori',list(CATS),format_func=CATS.get,key='detect_cat')
    options = frozen[frozen.category==cat].index.tolist()
    mid = right.selectbox('Model',options,index=options.index(RECOMMENDED[cat]),format_func=label,key=f'detect_model_{cat}')
    spec = frozen.loc[mid]
    st.caption(f'Skorlama: {spec.method} · Eşik: {spec.threshold:.6f} · Karar: skor > eşik')
    if not bool(spec.pilot_eligible):
        st.warning('Bu model pilot uygunluk koşulunu karşılamamıştır; keşifsel alternatiftir.')
    image = upload('detect_image')
    if image is not None:
        if st.button('Görüntüyü analiz et',type='primary',key='detect_run'):
            try:
                with st.spinner('Görüntü analiz ediliyor...'):
                    show_result(image,predict(image,mid))
            except Exception as exc:
                st.error(f'Analiz tamamlanamadı: {exc}')
        else:
            st.image(image,width=300)
with b:
    cat = st.selectbox('Karşılaştırma kategorisi',list(CATS),format_func=CATS.get,key='compare_cat')
    subset = real[real.category==cat]
    metric = st.selectbox('Performans metriği',list(METRICS),format_func=METRICS.get)
    chart = subset.set_index('model_id')[[metric]]*100
    chart.index = [label(mid) for mid in chart.index]
    st.bar_chart(chart,y_label='Yüzde')
    table(subset)
    st.caption('Resmî VisA test sonuçları daha önce görülmüştür; nihai seçim keşifsel niteliktedir.')
    chosen = st.multiselect('Canlı karşılaştırma modelleri',subset.model_id.tolist(),default=subset.model_id.tolist(),format_func=label,key=f'compare_models_{cat}')
    image = upload('compare_image')
    if image is not None and st.button('Modelleri karşılaştır',type='primary',disabled=not chosen):
        results = []
        with st.spinner('Modeller analiz ediliyor...'):
            for mid in chosen:
                try:
                    results.append(predict(image,mid))
                except Exception as exc:
                    st.error(f'{label(mid)}: {exc}')
        if results:
            st.dataframe(pd.DataFrame([{ 'Model':r['model'],'Karar':r['decision'],'Skor':r['score'],'Eşik':r['threshold'],'Süre (ms)':r['elapsed']} for r in results]),hide_index=True)
            for r in results:
                with st.expander(r['model']+' — '+r['decision']):
                    show_result(image,r)
    st.caption('Ham skorlar ve bağımsız renk ölçekleri modeller arasında doğrudan karşılaştırılamaz.')
with c:
    st.subheader('Nihai deney sonuçları')
    split = st.radio('Değerlendirme kümesi',['official_test_exploratory','new_synthetic'],format_func=lambda x: 'Gerçek VisA testi (keşifsel)' if x=='official_test_exploratory' else 'Sentetik kusurlar',horizontal=True)
    table(final[final.split==split])
    st.caption('Sentetik örnekler bağımsız gerçek test değildir. Piksel metrikleri yaklaşık hesaplanmıştır.')
    st.subheader('Önceki deneyler')
    paths = sorted(p for base in (BASE,OUT) for p in base.rglob('*summary.csv') if FINAL not in p.parents)
    if paths:
        path = st.selectbox('Deney sonuç dosyası',paths,format_func=lambda p:str(p.relative_to(ROOT/'results')))
        try:
            st.dataframe(read(path),hide_index=True,width='stretch')
        except Exception as exc:
            st.error(str(exc))
    for title, path in [('Hata analizi',OUT/'failure_analysis/selected_cases.csv'),('Kapsül bazlı keşifsel deney',BASE/'capsule_level/experiment_v1/full/test_predictions.csv')]:
        with st.expander(title):
            if path.is_file():
                st.dataframe(read(path),hide_index=True,width='stretch')
            else:
                st.info('Sonuç dosyası yerel dizinde bulunamadı.')
    st.caption('Kapsül segmentasyonu ve kapsül bazlı deneyler canlı tahmin hattında kullanılmaz.')
with d:
    st.subheader('Araştırma amacı')
    st.write('Normal görüntülerden oluşturulan özellik belleğine aydınlatma çeşitliliği eklemenin anomali tespitine etkisini araştırmak ve kategoriye özgü alternatif yöntemleri değerlendirmek.')
    st.subheader('Veri kümesi — VisA')
    st.dataframe(pd.DataFrame([['Candle',720,180,100,100],['Capsules',433,109,60,100],['PCB1',723,181,100,100]],columns=['Kategori','Eğitim','Doğrulama','Normal test','Kusurlu test']),hide_index=True)
    st.write('1.876 eğitim, 470 normal doğrulama ve 560 benzersiz test görüntüsü.')
    st.subheader('Yöntem ve sınırlılıklar')
    st.write('PatchCore, DINOv2, katman birleştirme, CutPaste ve bölgesel özellik çıkarımı. Nihai model eşikleri sabittir. Sonradan geliştirilen modeller keşifsel olarak değerlendirilmiştir; bağımsız saha doğrulaması yapılmamıştır.')
    st.caption('Bilgisayar Görmesi · 2026–2027 Güz')
    st.markdown('[VisA veri kümesi](https://github.com/amazon-science/spot-diff)')
st.divider()
st.caption('IndustrialAnomalyDetection | Bilgisayar Görmesi Projesi')

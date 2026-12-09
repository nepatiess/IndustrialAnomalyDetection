import sys
import gc
import time
import hashlib
import json
import tempfile
from pathlib import Path
import streamlit as st
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from controlled_common import DEVICE, OUT, get_all_model_configs, load_model, preprocess, ModelConfig
st.set_page_config(page_title='Endüstriyel Anomali Tespiti', layout='wide')
CONFIGS = get_all_model_configs() + [
    ModelConfig(c, 'tiled', 42, 256, OUT/'tiled_exploratory/models'/c/'tiled_memory_bank.pt')
    for c in ('capsules', 'pcb1')
] + [ModelConfig('capsules', 'efficientad10000', 42, 256,
    OUT/'efficientad_exploratory/checkpoint_10000/capsules/efficientad_model.pt', 0)]
assert len(CONFIGS) == len({c.model_id for c in CONFIGS}) == 34
CAL = OUT / 'calibration/calibrated_thresholds.csv'
CATEGORIES = {'candle':'Mum (Candle)', 'capsules':'Kapsül (Capsules)', 'pcb1':'Devre Kartı (PCB1)'}
NAMES = {'baseline':'PatchCore Temel', 'lighting':'PatchCore Aydınlatmalı', 'padim':'PaDiM', 'brightness':'Parlaklık', 'contrast':'Kontrast', 'shadow':'Gölge', 'bank8192':'PatchCore Bank 8192', 'resolution384':'PatchCore 384', 'resolution384_patch256':'PatchCore 384 / 256 patch'}
NAMES.update({'regional': 'Regional PatchCore', 'tiled': 'Tiled PatchCore', 'efficientad10000': 'EfficientAD (10.000 adım)'})
def model_label(c):
    return f'{NAMES[c.model]} | seed {c.seed} | {c.image_size} px'
def read_table(relative, count=None):
    path = OUT / relative
    df = pd.read_csv(path, float_precision='round_trip')
    if count is not None and len(df) != count:
        raise ValueError(f'{relative}: beklenen {count}, bulunan {len(df)}')
    return df
try:
    efficient = json.loads((OUT/'efficientad_exploratory/checkpoint_10000/capsules/metrics.json').read_text(encoding='utf-8'))
    efficient.update(model_id='capsules/efficientad10000/seed42', category='capsules', model='efficientad10000', seed=42, image_size=256)
    calibration = pd.concat([
        read_table('calibration/calibrated_thresholds.csv', 27),
        read_table('pcb1_exploratory/calibration/calibrated_thresholds.csv', 3),
        read_table('regional_exploratory/calibration/calibrated_thresholds.csv', 1),
        read_table('tiled_exploratory/calibration/calibrated_thresholds.csv', 2),
        pd.DataFrame([efficient])
    ], ignore_index=True).set_index('model_id')    
    assert calibration.index.is_unique
    if set(calibration.index) != {c.model_id for c in CONFIGS} or not np.isfinite(calibration.threshold).all():
        raise ValueError('Kalibrasyon kayıtları geçersiz.')
except Exception as exc:
    st.error(f'Kalibrasyon yüklenemedi: {exc}')
    st.stop()
def synchronize():
    if DEVICE == 'cuda': torch.cuda.synchronize()
def run_inference(image, config):
    row = calibration.loc[config.model_id]
    with config.checkpoint.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != row.checkpoint_sha256 or int(row.image_size) != config.image_size:
        raise ValueError('Checkpoint ve kalibrasyon eşleşmiyor.')
    if config.model in ('tiled', 'efficientad10000'):
        if config.model == 'tiled':
            from calibrate_tiled_patchcore import load_tiled, predict_tiled
            model, meta = load_tiled(config.category)
            predict = predict_tiled
        else:
            from evaluate_efficientad_severity import load_efficient, predict_efficient
            model, meta = load_efficient(config.category)
            predict = predict_efficient
        try:
            if meta['checkpoint_sha256'] != digest:
                raise ValueError('Model özeti eşleşmiyor.')
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/'input.png'
                image.convert('RGB').save(path)
                synchronize()
                start = time.perf_counter()
                score, amap, _ = predict(model, path)
                synchronize()
                elapsed = (time.perf_counter()-start)*1000
            if not np.isfinite(score) or amap.ndim != 2 or not np.isfinite(amap).all():
                raise ValueError('Geçersiz tahmin çıktısı.')
            return float(score), amap, elapsed, float(row.threshold)
        finally:
            del model
            gc.collect()
            if DEVICE == 'cuda': torch.cuda.empty_cache()
    model = load_model(config)
    try:
        tensor = preprocess(image, config.image_size)
        with torch.inference_mode():
            for _ in range(5):
                model.model(tensor)
            synchronize()
            start = time.perf_counter()
            output = model.model(tensor)
            synchronize()
            elapsed = (time.perf_counter()-start)*1000
        score = float(output.pred_score.item())
        amap = output.anomaly_map.squeeze().detach().cpu().numpy()
        if not np.isfinite(score) or not np.isfinite(amap).all() or amap.ndim != 2:
            raise ValueError('Geçersiz tahmin çıktısı.')
        return score, amap, elapsed, float(row.threshold)
    finally:
        del model
        gc.collect()
        if DEVICE == 'cuda': torch.cuda.empty_cache()

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        max-width: 1500px;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        padding: 16px;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
    }

    .stButton > button {
        border-radius: 8px;
        min-height: 42px;
    }

    h1 {
        letter-spacing: -0.8px;
    }
</style>
""", unsafe_allow_html=True)



def show_heatmap(image, anomaly_map):

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4)
    )

    resized = image.resize(
        (
            anomaly_map.shape[1],
            anomaly_map.shape[0],
        ),
        Image.Resampling.BILINEAR,
    )

    axes[0].imshow(resized)
    axes[0].set_title("Orijinal Görüntü")

    heat = axes[1].imshow(
        anomaly_map,
        cmap="jet",
    )

    axes[1].set_title("Anomali Isı Haritası")

    colorbar = fig.colorbar(
        heat,
        ax=axes[1],
        fraction=0.046,
    )

    colorbar.set_label("Anomali Yoğunluğu")

    axes[2].imshow(resized)

    axes[2].imshow(
        anomaly_map,
        cmap="jet",
        alpha=0.45,
    )

    axes[2].set_title("Anomali haritası bindirmesi")

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)



COLUMN_NAMES = {
    "threshold": "Kalibre Edilmiş Eşik",
    "validation_count": "Doğrulama Örnek Sayısı",
    "validation_fpr": "Doğrulama Yanlış Pozitif Oranı",
    "accuracy": "Doğruluk",
    "precision": "Kesinlik",
    "recall": "Duyarlılık",
    "f1_score": "F1 Skoru",
    "f1": "F1 Skoru",
    "fpr": "Yanlış Pozitif Oranı",
    "balanced_accuracy": "Dengeli Doğruluk",
    "specificity": "Özgüllük",
    "false_positive_rate": "Yanlış Pozitif Oranı",
    "tn": "Doğru Negatif", "fp": "Yanlış Pozitif",
    "fn": "Yanlış Negatif", "tp": "Doğru Pozitif",
    "category": "Kategori",
    "model": "Model",
    "sample_count": "Örnek Sayısı",
    "image_auroc": "Görüntü AUROC",
    "pixel_auroc": "Piksel AUROC",
    "average_precision": "Ortalama Kesinlik (AP)",
    "device": "Cihaz",
    "gpu": "Ekran Kartı",
    "os": "İşletim Sistemi",
    "torch_version": "PyTorch Sürümü",
    "cuda_version": "CUDA Sürümü",
    "batch_size": "Yığın Boyutu",
    "image_size": "Görüntü Boyutu",
    "benchmark_images": "Ölçüm Görüntüsü Sayısı",
    "warmup": "Isınma Tekrarı",
    "repeats": "Ölçüm Tekrarı",
    "checkpoint_size_mib": "Kayıt Dosyası (MiB)",
    "parameter_size_mib": "Parametre Boyutu (MiB)",
    "buffer_size_mib": "Buffer Boyutu (MiB)",
    "total_tensor_size_mib": "Toplam Tensör Boyutu (MiB)",
    "mean_inference_ms": "Ortalama Çıkarım (ms)",
    "std_inference_ms": "Standart Sapma (ms)",
    "median_inference_ms": "Medyan Çıkarım (ms)",
    "p95_inference_ms": "P95 Çıkarım (ms)",
    "min_inference_ms": "En Düşük Süre (ms)",
    "max_inference_ms": "En Yüksek Süre (ms)",
    "fps": "FPS",
    "initial_gpu_memory_mib": "Başlangıç GPU Belleği (MiB)",
    "peak_gpu_memory_mib": "Tepe GPU Belleği (MiB)",
    "extra_gpu_memory_mib": "Ek GPU Belleği (MiB)",
    "filename": "Dosya Adı",
    "group": "Hata Grubu",
    "ground_truth": "Gerçek Sınıf",
    "baseline_score": "Temel Model Skoru",
    "lighting_score": "Aydınlatmalı Model Skoru",
    "baseline_threshold": "Temel Model Eşiği",
    "lighting_threshold": "Aydınlatmalı Model Eşiği",
    "baseline_detected": "Temel Model Tespiti",
    "lighting_detected": "Aydınlatmalı Model Tespiti",
    "baseline_result": "Temel Model Sonucu",
    "lighting_result": "Aydınlatmalı Model Sonucu",
    "baseline_score_ratio": "Temel Model Skor/Eşik Oranı",
    "lighting_score_ratio": "Aydınlatmalı Model Skor/Eşik Oranı",
    "visualization": "Görsel Dosyası",
    "case_id": "Örnek Numarası",
    "case_number": "Örnek Numarası",
    "visual_analysis": "Görsel Analiz",
    "failure_analysis": "Hata Analizi",
    "classification_analysis": "Sınıflandırma Analizi",
    "possible_cause": "Olası Hata Nedeni",
    "observation": "Gözlem",
    "analysis": "Değerlendirme",
}


def translate_dataframe(df):

    df = df.copy()

    if "category" in df.columns:
        df["category"] = df["category"].replace({
            "candle": "Mum",
            "capsules": "Kapsül",
            "pcb1": "Devre Kartı",
        })

    if "model" in df.columns:
        df["model"] = df["model"].replace({
            "baseline": "PatchCore - Temel",
            "lighting": "PatchCore - Aydınlatmalı",
            "padim": "PaDiM",
            "bank8192": "PatchCore Bank 8192",
            "resolution384": "PatchCore 384",
            "resolution384_patch256": "PatchCore 384 / 256 patch",
            "regional": "Regional PatchCore",
        })

    if "group" in df.columns:
        df["group"] = df["group"].replace({
            "both_missed": "İki model de başarısız",
            "baseline_only": "Yalnızca temel model başarılı",
            "lighting_only": "Yalnızca aydınlatmalı model başarılı",
        })

    for column in [
        "baseline_result",
        "lighting_result",
    ]:
        if column in df.columns:
            df[column] = df[column].replace({
                "TP": "Doğru Pozitif",
                "FN": "Yanlış Negatif",
                "FP": "Yanlış Pozitif",
                "TN": "Doğru Negatif",
            })

    for column in [
        "baseline_detected",
        "lighting_detected",
    ]:
        if column in df.columns:
            df[column] = df[column].replace({
                True: "Tespit edildi",
                False: "Tespit edilemedi",
            })

    if "ground_truth" in df.columns:
        df["ground_truth"] = df["ground_truth"].replace({
            1: "Anomalili",
            0: "Normal",
        })

    if 'model' in df.columns:
        df['model'] = df['model'].replace(NAMES)
    if 'experiment_type' in df.columns:
        df['experiment_type'] = df['experiment_type'].replace({'controlled':'Kontrollü','exploratory':'Keşifsel'})
    return df.rename(columns={**COLUMN_NAMES, 'experiment_type':'Deney türü'})




def show_csv(relative, count=None, category=None):
    try:
        df = read_table(relative, count)
        if category and 'category' in df: df = df[df.category == category]
        st.dataframe(translate_dataframe(df), hide_index=True, width='stretch')
    except Exception as exc: st.error(f'{relative}: {exc}')
def figure(name):
    path = OUT / 'figures' / (name + '.png')
    if path.is_file(): st.image(str(path), width='stretch')
    else: st.error(f'Grafik eksik: {path.name}')
def figures(*names):
    for name in names: figure(name)
def upload(key):
    file = st.file_uploader('Ürün görüntüsü', type=['jpg','jpeg','png'], key=key)
    if file is not None:
        try:
            with Image.open(file) as source: return source.convert('RGB')
        except Exception as exc: st.error(f'Görüntü okunamadı: {exc}')
def available_models(category, advanced=False):
    options = [c for c in CONFIGS if c.category == category]
    return options if advanced else [c for c in options if c.seed == 42 and c.model in ('baseline', 'lighting', 'padim')]

def model_display(c, advanced=False):
    return model_label(c) if advanced else NAMES[c.model]

def analyze(image, config):
    score, amap, elapsed, threshold = run_inference(image, config)
    decision = 'Anomalili' if score >= threshold else 'Normal'
    deviation = 100 * (score - threshold) / threshold if threshold > 0 else None
    return {'config': config, 'score': score, 'map': amap, 'elapsed': elapsed,
            'threshold': threshold, 'decision': decision, 'deviation': deviation}

def show_result(image, r):
    cols = st.columns(4)
    cols[0].metric('Anomali skoru', f"{r['score']:.4f}")
    cols[1].metric('Kalibre eşik', f"{r['threshold']:.4f}")
    cols[2].metric('Canlı işlem süresi' if r['config'].model in ('tiled','efficientad10000') else 'Model çıkarımı', f"{r['elapsed']:.2f} ms")
    cols[3].metric('Karar', r['decision'])
    if r['deviation'] is not None:
        st.caption(f"Eşikten sapma: {r['deviation']:+.2f}% (olasılık değildir).")
    show_heatmap(image, r['map'])

def comparison_table(records, advanced):
    return pd.DataFrame([{'Model': model_display(r['config'], advanced),
        'Karar': r['decision'], 'Skor': round(r['score'], 4),
        'Eşik': round(r['threshold'], 4),
        'Eşikten sapma (%)': round(r['deviation'], 2) if r['deviation'] is not None else None,
        'Çıkarım (ms)': round(r['elapsed'], 2)} for r in records])

with st.sidebar:
    st.title('Görsel Denetim Laboratuvarı')
    st.write(f'Cihaz: {DEVICE.upper()}')
    if DEVICE == 'cuda': st.write(torch.cuda.get_device_name(0))
    st.write(f'VisA · 256 / 384 px · {len(CONFIGS)} model (24 kontrollü / 10 keşifsel)')
    st.caption('Kontrollü deney sonuçları')
st.title('Endüstriyel Anomali Tespiti')
st.write('Değişken aydınlatma koşullarında görsel kusur tespiti ve lokalizasyonu.')
for col, (label, value) in zip(st.columns(4), [('Kategori',3),('Deneysel model',len(CONFIGS)),('Test görüntüsü',560),('Hata örneği',24)]): col.metric(label,value)
tabs = st.tabs(['Anomali Tespiti','Model Karşılaştırması','Deneysel Sonuçlar','Performans Analizi','Hata Analizi','Proje Bilgileri'])
with tabs[0]:
    category = st.selectbox('Kategori', list(CATEGORIES), format_func=CATEGORIES.get, key='detect_category')
    labels = {'baseline': 'PatchCore – Temel Model', 'lighting': 'PatchCore – Aydınlatma Artırımlı', 'padim': 'PaDiM'}
    mode = st.radio('Anomali tespit modeli', list(labels), format_func=labels.get, key='detect_family')
    advanced = st.checkbox('Gelişmiş deney seçenekleri', key='detect_advanced')
    seed = 42
    if advanced:
        extras = [c.model for c in CONFIGS if c.category == category and c.model not in labels]
        if extras:
            extra = st.radio('Ek deney modeli', ['none'] + extras, format_func=lambda m: 'Ana modeli kullan' if m == 'none' else NAMES[m], key=f'detect_extra_{category}')
            if extra != 'none': mode = extra
            if category in ('pcb1','capsules') and extra != 'none':
                st.caption('Ek model: keşifsel deney.')
        if mode in ('baseline', 'lighting'):
            seed = st.radio('Seed', [42, 123, 2026], horizontal=True, key='detect_seed')
        else:
            st.caption('Bu model yalnızca seed 42 ile kullanılabilir.')
    config = next(c for c in CONFIGS if c.category == category and c.model == mode and c.seed == seed)
    image = upload('detect_upload')
    if image is not None:
        st.image(image, width=350)
        if st.button('Görüntüyü analiz et', type='primary'):
            try:
                with st.spinner('Analiz ediliyor...'):
                    r = analyze(image, config)
                show_result(image, r)
            except Exception as exc: st.exception(exc)
    st.caption('Skor olasılık değildir. Isı haritası kesin kusur maskesi değildir; renk ölçeği görüntüye göre değişir.')
with tabs[1]:
    category = st.selectbox('Kategori', list(CATEGORIES), format_func=CATEGORIES.get, key='compare_category')
    st.markdown('**Karşılaştırılacak modeller**')
    families = [m for m, label in labels.items() if st.checkbox(label, value=True, key=f'compare_family_{m}')]
    advanced = st.checkbox('Gelişmiş deney seçenekleri', key='compare_advanced')
    seeds = [42]
    extras = []
    if advanced:
        st.markdown('**Seed**')
        seeds = [n for col, n in zip(st.columns(3), [42, 123, 2026]) if col.checkbox(str(n), value=n == 42, key=f'compare_seed_{n}')]
        st.caption('Seed seçimi yalnızca temel ve aydınlatma artırımlı PatchCore modellerine uygulanır. PaDiM tek seed kullanır.')
        extra_options = [c.model for c in CONFIGS if c.category == category and c.model not in labels]
        if extra_options:
            st.markdown('**Ek deney modelleri**')
            extras = [m for m in extra_options if st.checkbox(NAMES[m], key=f'compare_extra_{category}_{m}')]
            if category in ('pcb1','capsules'): st.caption('Ek modeller keşifsel deneylerdir.')
    options = available_models(category, advanced)
    chosen = [c for c in options if (c.model in families and (c.model == 'padim' or c.seed in seeds)) or c.model in extras]
    st.caption(f'{len(chosen)} model seçildi.')
    image = upload('compare_upload')
    if image is not None and st.button('Seçilen modelleri karşılaştır', disabled=not chosen, type='primary'):
        records = []
        with st.spinner('Modeller analiz ediliyor...'):
            for c in chosen:
                try: records.append(analyze(image, c))
                except Exception as exc: st.error(f'{model_label(c)}: {exc}')
        if records:
            st.subheader('Karşılaştırma özeti')
            st.dataframe(comparison_table(records, advanced), hide_index=True, width='stretch')
            st.caption(f"{sum(r['decision'] == 'Anomalili' for r in records)} / {len(records)} başarılı çıkarım anomalili kararı verdi. Bu bir ortak model kararı değildir.")
            st.subheader('Görsel sonuçlar')
            for r in records:
                with st.expander(f"{model_display(r['config'], advanced)} — {r['decision']}"):
                    show_result(image, r)
    st.caption('Ham skorlar ve bağımsız renk ölçekleri modeller arasında doğrudan karşılaştırılamaz. Eşikten sapma bir güven olasılığı değildir.')
    with st.expander('Resmi test sonuçları'):
        try:
            df = read_table('final/final_test_summary.csv', 34)
            df = df[df.category == category]
            if not advanced:
                df = df[(df.seed == 42) & df.model.isin(['baseline', 'lighting', 'padim'])]
            columns = ['model', 'seed', 'image_size', 'image_auroc', 'pixel_auroc', 'recall', 'f1', 'fpr', 'experiment_type']
            st.dataframe(translate_dataframe(df[[c for c in columns if c in df.columns]]), hide_index=True, width='stretch')
        except Exception as exc: st.error(str(exc))
    with st.expander('Teknik detaylar ve kalibrasyon'):
        st.dataframe(translate_dataframe(calibration.loc[[c.model_id for c in options]].reset_index()), hide_index=True, width='stretch')
with tabs[2]:
    section = st.radio('Deney', ['Gerçek test','Kalibrasyon','Seed analizi','Ablation','Dayanıklılık','Capsules ek deneyleri','PCB1 ek deneyleri','Sentetik kusur şiddeti'],horizontal=True)
    if section=='Gerçek test':
        show_csv('final/final_test_summary.csv',34)
        final_category = st.selectbox('Grafik kategorisi', list(CATEGORIES), format_func=CATEGORIES.get, key='final_category')
        for kind in ('auroc','classification'):
            st.image(str(OUT/'final/figures'/f'{final_category}_{kind}.png'), width='stretch')
        figures('02_image_auroc','03_pixel_auroc','04_classification_metrics','05_confusion_matrices')
    elif section=='Kalibrasyon':
        st.write('Eşikler yalnızca normal doğrulama skorlarının 95. yüzdelik değerinden hesaplanır. Test FPR oranının %5 olması garanti edilmez.')
        st.dataframe(translate_dataframe(calibration.reset_index()), hide_index=True, width='stretch')
    elif section=='Seed analizi':
        st.caption('PatchCore: üç seed, sabit veri bölümü. PaDiM: tek seed. Sonuçlar betimseldir.')
        show_csv('seed_stability/seed_summary.csv',6)
        show_csv('seed_stability/seed_delta_summary.csv',3)
        figure('06_seed_stability')
    elif section=='Ablation':
        st.caption('Mum kategorisi, sentetik doğrulama; kusur türüne göre piksel AUROC hesaplanmamıştır.')
        show_csv('validation/ablation_validation_summary.csv',20)
        figure('07_ablation')
    elif section=='Dayanıklılık':
        st.caption('Sabit kalibrasyon eşikleri; görülmemiş koşullar yeni şiddet, konum veya dönüşüm birleşimleridir.')
        if not (OUT/'robustness/macro_robustness_summary.csv').is_file():
            st.warning('Dayanıklılık CSV klasörü eksik; teslimden önce mevcut sonuçlar geri yüklenmelidir.')
        show_csv('robustness/macro_robustness_summary.csv',9)
        show_csv('robustness/condition_seed_summary.csv',117)
        figures('08_robustness_known','09_robustness_unseen','10_robustness_fpr','11_local_shadow')
    elif section=='Capsules ek deneyleri':
        st.warning('Ek Capsules yapılandırmaları ilk test sonuçları görüldükten sonra araştırılmıştır; keşifsel sonuçlardır.')
        show_csv('final/final_test_summary.csv',34,'capsules')
        figure('15_capsules_tradeoff')
    elif section=='PCB1 ek deneyleri':
        st.warning('PCB1 ek deneyleri ilk test sonuçları görüldükten sonra planlanmıştır; bağımsız doğrulama değildir. Regional model Recall ve F1 değerlerini artırmış, ancak yanlış alarm oranı yükselmiş ve görüntü AUROC düşmüştür. Tek seed ile değerlendirilmiştir.')
        show_csv('final/final_test_summary.csv',34,'pcb1')
        for name in ('01_auroc','02_classification','03_cost','04_tradeoff'):
            path = OUT/'pcb1_exploratory/figures'/f'{name}.png'
            if path.is_file(): st.image(str(path),width='stretch')
            else: st.error(f'Grafik eksik: {path.name}')
    elif section=='Sentetik kusur şiddeti':
        st.caption('Keşifsel pilot: kategori başına 4 normal doğrulama görüntüsü, 36 sentetik kusur. Eşleştirilmiş örnekler bağımsız değildir; resmi test değildir.')
        show_csv('surface_severity_evaluation/severity_summary.csv',480)
        show_csv('surface_map_diagnostics/map_diagnostics_overall.csv',30)
        st.subheader('Regional PatchCore')
        show_csv('regional_exploratory/surface_severity_evaluation/severity_summary.csv',16)
        show_csv('regional_exploratory/surface_severity_evaluation/map_diagnostics_overall.csv',1)
        show_csv('tiled_exploratory/surface_severity_evaluation/severity_summary.csv',32)
        show_csv('efficientad_exploratory/checkpoint_10000/surface_severity_evaluation/severity_summary.csv',16)
        st.caption('Regional model sentetik kusurlarda karar eşiğini aşamamıştır. Ham skorlar farklı modeller arasında doğrudan karşılaştırılamaz.')
with tabs[3]:
    show_csv('final/final_benchmark_summary.csv',34)
    cost_category = st.selectbox('Grafik kategorisi', list(CATEGORIES), format_func=CATEGORIES.get, key='cost_category')
    for kind in ('latency','memory'):
        st.image(str(OUT/'final/figures'/f'{cost_category}_{kind}.png'), width='stretch')
    st.caption('Tiled benchmark dört ileri geçişi içerir; canlı ek modellerde süre ön işleme ve harita işlemlerini de içerir. Bu süreler doğrudan benchmark ile kıyaslanamaz.')
    figures('12_mean_inference_ms','13_peak_gpu_memory_mib','14_model_sizes')
    st.caption('Canlı çıkarım süresi tek ölçümdür; tekrarlı benchmark sonuçları ayrı gösterilir. Checkpoint boyutu toplam tensör boyutundan farklıdır.')
with tabs[4]:
    try:
        cases=read_table('failure_analysis/selected_cases.csv',24)
        details=read_table('failure_analysis/model_failure_details.csv',72)
        cid=st.selectbox('Hata örneği',cases.case_id.tolist(),format_func=lambda x:f'Örnek {x:02d}')
        row=cases.set_index('case_id',verify_integrity=True).loc[cid]
        st.write(f'{CATEGORIES[row.category]} | {row.failure_type} | {row.filename}')
        path=OUT/'failure_analysis'/f'case_{cid:02d}.png'
        if path.is_file(): st.image(str(path), width='stretch')
        else: st.error(f'Görsel eksik: {path.name}')
        st.dataframe(translate_dataframe(details[details.case_id==cid]),hide_index=True)
        for label, field in [('Gözlem','manual_observation'),('Olası neden','possible_cause'),('Çözüm önerisi','proposed_solution')]:
            st.markdown(f'**{label}:** {row[field] if pd.notna(row[field]) else "Eksik"}')
        with st.expander('24 örneğin tamamı'): st.dataframe(translate_dataframe(cases),hide_index=True)
        figure('16_failure_distribution')
        st.caption('Seçilmiş hata örnekleri tüm test kümesini temsil etmez. Nedenler ve çözümler hipotezdir.')
    except Exception as exc: st.exception(exc)
with tabs[5]:
    st.write('Araştırma sorusu: Normal görüntülerden oluşturulan özellik belleğine aydınlatma çeşitliliği eklemek, değişken ışık altında anomali tespitini nasıl etkiler?')
    st.markdown('PatchCore: WideResNet50-2, layer2/3; PaDiM: ResNet18, layer1/2/3. Ana PatchCore modellerinde eşit bellek boyutu ve eşleştirilmiş patch örneklemesi kullanılmıştır.')
    st.write('VisA: 1876 eğitim, 470 normal doğrulama, 560 resmi test görüntüsü. Test bölümü korunmuştur.')
    st.write('34 model konfigürasyonu (24 kontrollü, 10 keşifsel), 6320 resmi test tahmini (560 benzersiz test görüntüsü). Regional model yalnızca PCB1 için eğitim sırasında ROI tabanlı patch seçimi kullanır; çıkarım tam görüntü üzerindedir. Tiled PatchCore dört örtüşen bölgeyi işler. EfficientAD 10.000 adımlık keşifsel checkpoint kullanır.')
    figure('01_dataset_distribution')
    st.caption('Kontrollü protokol düzeltmesi ilk test sonuçları görüldükten sonra yapılmıştır. Bulgular kategoriye ve aydınlatma koşuluna bağlıdır; endüstriyel saha doğrulaması değildir.')
st.divider()
st.caption('Bilgisayar Görmesi Projesi | VisA | PatchCore, PaDiM ve EfficientAD')
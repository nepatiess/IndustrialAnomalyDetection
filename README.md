<img src="(https://raw.githubusercontent.com/nepatiess/IndustrialAnomalyDetection/refs/heads/main/demo/images/Data.png)" >

# IndustrialAnomalyDetection

Endüstriyel görüntülerde derin öğrenme tabanlı anomali tespiti, kusur lokalizasyonu ve aydınlatma dayanıklılığı analizi.

## Projenin Amacı

Bu proje, endüstriyel kalite kontrol süreçlerinde normal ve kusurlu ürünlerin otomatik olarak ayırt edilmesini amaçlamaktadır. Farklı anomali tespit yöntemleri karşılaştırılarak aydınlatma değişikliklerinin model performansı üzerindeki etkileri incelenmiştir.

## Araştırma Sorusu

PatchCore modelinin özellik belleğine aydınlatma çeşitliliği kazandırılması, endüstriyel anomali tespit performansını ve farklı aydınlatma koşullarına karşı dayanıklılığını nasıl etkiler?

## Özgün Katkı

- Aydınlatma çeşitliliği içeren PatchCore özellik belleği.
- Eşit bellek kapasitesi altında kontrollü model karşılaştırmaları.
- Parlaklık, kontrast ve bölgesel gölge dönüşümlerinin ayrı ayrı incelenmesi.
- Üç farklı rastgelelik tohumu ile kararlılık analizi.
- Sentetik kusurlar üzerinde şiddet ve lokalizasyon analizleri.
- Alternatif bölgesel ve parçalı görüntü işleme yaklaşımları.
- İnteraktif model karşılaştırma ve anomali tespit uygulaması.

## Veri Kümesi

Projede Visual Anomaly (VisA) veri kümesinin üç kategorisi kullanılmıştır.

| Kategori | Eğitim | Doğrulama | Normal test | Kusurlu test |
|---|---:|---:|---:|---:|
| Candle | 720 | 180 | 100 | 100 |
| Capsules | 433 | 109 | 60 | 100 |
| PCB1 | 723 | 181 | 100 | 100 |
| Toplam | 1876 | 470 | 260 | 300 |

Eğitim ve doğrulama kümeleri normal görüntülerden oluşmaktadır. Resmî test ayrımı korunmuştur.

Veri kümesi: https://github.com/amazon-science/spot-diff

## Kullanılan Modeller

| Model | Açıklama |
|---|---|
| PatchCore Baseline | Standart özellik belleği |
| Lighting PatchCore | Aydınlatma çeşitliliği içeren özellik belleği |
| PaDiM | İstatistiksel özellik dağılımı tabanlı yöntem |
| Brightness PatchCore | Parlaklık dönüşümü |
| Contrast PatchCore | Kontrast dönüşümü |
| Shadow PatchCore | Bölgesel gölge dönüşümü |
| Bank8192 PatchCore | Genişletilmiş bellek kapasitesi |
| Resolution384 PatchCore | Yüksek çözünürlüklü giriş |
| Resolution384 Patch256 | Artırılmış özellik örnekleme sayısı |
| Regional PatchCore | Bölgesel özellik örnekleme |
| Tiled PatchCore | Görüntünün örtüşen parçalara ayrılması |
| EfficientAD | Alternatif öğrenci-öğretmen mimarisi |

## Deneysel Çalışmalar

- İlk deney aşamasında 34 model konfigürasyonu (sonraki iyileştirmeler hariç)
- 24 kontrollü deney konfigürasyonu
- 10 keşifsel deney konfigürasyonu
- 560 benzersiz gerçek test görüntüsü
- 6320 gerçek test tahmini
- 3400 zamanlanmış performans ölçümü
- 24 ayrıntılı hata analizi örneği

### Kontrollü Deney Sonuçları

Üç farklı rastgelelik tohumu üzerinden hesaplanan ortalama görüntü düzeyi AUROC ve F1 değerleri:

| Kategori | Baseline AUROC | Lighting AUROC | Baseline F1 | Lighting F1 |
|---|---:|---:|---:|---:|
| Candle | %81,32 | %81,57 | %58,28 | %62,29 |
| Capsules | %67,56 | %68,83 | %41,11 | %49,50 |
| PCB1 | %81,13 | %74,52 | %40,53 | %39,44 |

Aydınlatma çeşitliliğinin etkisinin kategoriye bağlı olduğu görülmüştür. Candle ve Capsules kategorilerinde ortalama F1 değerleri artarken PCB1 kategorisinde aynı iyileşme elde edilememiştir.

### Değerlendirme Metrikleri

- Image-level AUROC
- Pixel-level AUROC
- Average Precision
- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1-Score
- False Positive Rate
- Confusion Matrix
- Inference Time
- FPS
- GPU Memory Usage
- Model Size

Nihai sonuç dosyaları:

- `results/controlled_experiment/final/final_test_summary.csv`
- `results/controlled_experiment/final/final_benchmark_summary.csv`

## Nihai Model Karşılaştırması

Seed 42 ile sabitlenen dokuz yapılandırmanın resmî test ayrımındaki **keşifsel** sonuçları aşağıdadır. Bu sonuçlar bağımsız bir doğrulama kümesindeki başarı olarak yorumlanmamalıdır.

| Kategori | Model | AUROC | Recall | Precision | F1 | Piksel AUROC |
|---|---|---:|---:|---:|---:|---:|
| candle | PatchCore | %86,04 | %67,00 | %87,01 | %75,71 | %95,64 |
| candle | DINOv2 (önerilen) | %94,86 | %83,00 | %93,26 | %87,83 | %97,59 |
| candle | Pooled WRN50 L2+L3 | %95,92 | %92,00 | %88,46 | %90,20 | %99,07 |
| capsules | PatchCore | %74,95 | %38,00 | %90,48 | %53,52 | %93,87 |
| capsules | CutPaste V1 (önerilen) | %76,48 | %51,00 | %92,73 | %65,81 | %96,50 |
| capsules | Regional ImageNet | %84,28 | %48,00 | %92,31 | %63,16 | %96,23 |
| pcb1 | PatchCore | %85,92 | %24,00 | %96,00 | %38,40 | %97,93 |
| pcb1 | Pooled WRN50 L2 (önerilen) | %93,69 | %76,00 | %90,48 | %82,61 | %98,96 |
| pcb1 | DINOv2 | %90,45 | %71,00 | %86,59 | %78,02 | %98,65 |

Önerilen modeller uygulamadaki varsayılan tercihlerdir; her metrikte en yüksek sonucu veren model olmak zorunda değildir. Regional ImageNet pilot uygunluk koşulunu karşılamamıştır. Kapsül bazlı SAM/PatchCore ve skor birleştirme deneyleri araştırılmış ancak nihai canlı model seçimine alınmamıştır.

Sonuçlar: `results/improvement_experiment/final_validation/final_summary.csv` ve `frozen_candidates.csv` (aynı dizin).

## Uygulama

Streamlit arayüzü dört bölümden oluşur:

1. **Anomali Tespiti:** Görüntü yükleme, kategori ve model seçimi, sabit eşik ile karar, skor ve ısı haritası.
2. **Model Karşılaştırması:** Aynı görüntü üzerinde kategoriye ait üç modelin karşılaştırılması.
3. **Deneysel Analiz:** Saklanan araştırma ve iyileştirme sonuçları.
4. **Proje Bilgileri:** Veri kümesi ve yöntem bilgileri.

Canlı tahmin için CUDA gereklidir. Dokuz modelin yerel ortamda canlı çıkarımı denenmiştir.

## Kullanılan Teknolojiler

- Python 3.12.7
- PyTorch 2.14.1
- Torchvision
- Anomalib 2.7.0
- Streamlit 1.67.0
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Segment Anything
- CUDA

## Geliştirme Ortamı

| Donanım / Yazılım | Özellik |
|---|---|
| İşletim sistemi | Windows 10 |
| İşlemci | Intel Core i7-11800H |
| RAM | 16 GB |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU |
| VRAM | 6 GB |
| PyTorch CUDA sürümü | 12.6 |
| cuDNN | 9.10.2 |

Ayrıntılı ortam bilgileri `environment/` klasöründe bulunmaktadır.

## Kurulum

### 1. GitHub deposunu klonlayın

```powershell
git clone https://github.com/nepatiess/IndustrialAnomalyDetection.git
cd IndustrialAnomalyDetection
```

### 2. Sanal ortam oluşturun

```powershell
python -m venv .venv
```

### 3. Sanal ortamı etkinleştirin

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Bağımlılıkları yükleyin

CUDA destekli PyTorch paketleri için ilgili PyTorch paket indeksini kullanın.

```powershell
python -m pip install --upgrade pip
python -m pip install -r environment/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

### 5. Model ağırlıklarını indirin

Model ağırlıkları boyutları nedeniyle GitHub deposuna eklenmemiştir.

[Google Drive – Model Ağırlıkları ve Proje Dosyaları](https://drive.google.com/drive/folders/11qLWCTluhC1WllZ6wM3ZEOjuJGcsPnOH?usp=drive_link)

`IndustrialAnomalyDetection_weights.zip` dosyasını indirin ve proje ana dizinine çıkartın.

Arşiv içerisindeki `results/` ve `weights/` klasörlerinin mevcut proje klasörleriyle birleşmesini sağlayın. Dosya yollarını değiştirmeyin.

### 6. Veri kümesini hazırlayın

VisA veri kümesini resmî kaynağından indirin ve `datasets/VisA/` dizinine yerleştirin.

Veri ayrımında `configs/splits/visa_splits_seed42.csv` dosyasını esas alın.

### 7. Uygulamayı başlatın

```powershell
python -m streamlit run app.py
```

Tarayıcı üzerinden `http://localhost:8501` adresini açın.

## Eğitim ve Değerlendirme

Kontrollü PatchCore eğitimleri:

```powershell
python src/train_controlled_patchcore.py
```

Model eşiklerinin kalibrasyonu:

```powershell
python src/calibrate_controlled_thresholds.py
```

Gerçek test değerlendirmesi:

```powershell
python src/evaluate_controlled_test.py
```

Nihai model değerlendirmesi (gerekli deney girdileri ve ağırlıklar mevcutsa):

```powershell
python src/improvement/run_final_validation.py
```

Tamamlanan bazı analiz ve grafik üretim betikleri ile ara deney çıktıları yerel arşive taşınmıştır; eski deneylerin yeniden çalıştırılması bunların geri yüklenmesini gerektirebilir.

Eğitim ve değerlendirme işlemleri ilgili veri kümesinin ve gerekli model dosyalarının hazırlanmasını gerektirir. Hazır ağırlıklarla uygulamayı kullanmak için yeniden eğitim yapılması zorunlu değildir.

## Proje Yapısı

```text
IndustrialAnomalyDetection/
├── app.py
├── README.md
├── .gitignore
├── src/
├── configs/
├── datasets/
├── environment/
├── experiments/
├── results/
│   ├── audit/
│   ├── controlled_experiment/
│   ├── improvement_experiment/
│   └── models/
├── weights/
├── report/
└── demo/
```

Veri kümesi ve model ağırlıkları haricî kaynaklardan sağlanmaktadır.

## Sınırlılıklar

- Aydınlatma çeşitliliği bütün kategorilerde aynı performans artışını sağlamamıştır.
- Bazı küçük ve düşük kontrastlı kusurlar tespit edilememiştir.
- Normal doğrulama görüntüleri üzerinden belirlenen eşikler yanlış alarm oranını kontrol etmeyi amaçlamaktadır ancak yüksek recall değerini garanti etmemektedir.
- Test sonuçları görüldükten sonra geliştirilen ek model konfigürasyonları keşifsel olarak değerlendirilmiştir.
- Kontrollü protokolde yapılan düzeltmelerden önce test sonuçları görülmüştür.
- EfficientAD modeli 70.000 adımlık hedef yerine 10.000 adımlık kayıt üzerinden değerlendirilmiştir.
- Performans ölçümleri kullanılan donanıma bağlıdır.
- Anomali skorları doğrudan olasılık olarak yorumlanmamalıdır.
- Anomali ısı haritaları kesin segmentasyon maskeleri değildir.

## Kaynaklar

- Zou et al. — Spot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation, 2022.
- Roth et al. — Towards Total Recall in Industrial Anomaly Detection, 2022.
- Defard et al. — PaDiM: A Patch Distribution Modeling Framework for Anomaly Detection and Localization, 2021.
- Batzner et al. — EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies, 2024.
- Kirillov et al. — Segment Anything, 2023.
- Anomalib: https://github.com/open-edge-platform/anomalib
- PyTorch: https://pytorch.org/
- Streamlit: https://streamlit.io/

## Akademik Bilgiler

- Ders: Bilgisayar Görmesi
- Proje: IndustrialAnomalyDetection
- Öğrenci: Zeynep Koz
- Öğrenci Numarası: 241001405
- Öğretim Üyesi: Dr. Öğr. Üyesi Fatma Betül Kara Ardaç
- Dönem: 2026–2027 Güz

## Model Ağırlıkları, Deney Dosyaları ve Demo Videosu

Geliştirilen Streamlit uygulamasının çalıştırılması,
model tahminleri ve örnek sonuçların yorumlanması
demo videosunda gösterilmektedir.

- [Model Ağırlıkları ve Deney Dosyaları](https://drive.google.com/drive/folders/11qLWCTluhC1WllZ6wM3ZEOjuJGcsPnOH)

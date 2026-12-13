# PixelLab

PixelLab, Mehmet Akif Ersoy Üniversitesi Bilişim Sistemleri ve Teknolojileri bölümü için geliştirilen interaktif bir temel görüntü işleme stüdyosudur.

## Phase 1 ve Phase 2

Bu sürümde JPG, JPEG, PNG, BMP ve WEBP yükleme, sentetik örnek görseller, gri tonlama, yeniden boyutlandırma, kırpma, çevirme ve normalizasyon işlemleri bulunur. Görüntüler RGB formatında ve varsayılan olarak bellekte işlenir.

Phase 2 ile Erosion, Dilation, Opening, Closing ve Morphological Gradient işlemleri; ayarlanabilir kernel, iterations, binary threshold, ön plan ters çevirme, kernel önizlemesi ve Matplotlib karşılaştırma grafiği eklenmiştir.

Phase 3 ile Salt, Pepper ve Salt-Pepper gürültü üretimi, morfolojik gürültü temizleme, MSE/PSNR ve değişen piksel metrikleri, exact/toleranslı RGB renk analizi, renk değiştirme, selective color ve RGB histogramı eklenmiştir.

## Kurulum ve çalıştırma

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
streamlit run app.py
```

## Proje yapısı

`src/transformations.py` temel algoritmaları, `src/morphology.py` morfolojik algoritmaları, `src/noise.py` gürültü araçlarını, `src/metrics.py` kalite metriklerini, `src/color_analysis.py` RGB analizini, `src/utils.py` doğrulama ve örnek görüntüleri, `components/` arayüz parçalarını, `tests/` otomatik testleri içerir. Algoritma karşılaştırma ve eğitim modu sonraki geliştirme aşamasındadır.

## Geliştirici

Metehan Günaydın · Mehmet Akif Ersoy Üniversitesi

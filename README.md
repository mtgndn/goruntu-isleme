# PixelLab

PixelLab, Mehmet Akif Ersoy Üniversitesi Bilişim Sistemleri ve Teknolojileri bölümü için geliştirilen interaktif bir temel görüntü işleme stüdyosudur.

## Phase 1 ve Phase 2

Bu sürümde JPG, JPEG, PNG, BMP ve WEBP yükleme, sentetik örnek görseller, gri tonlama, yeniden boyutlandırma, kırpma, çevirme ve normalizasyon işlemleri bulunur. Görüntüler RGB formatında ve varsayılan olarak bellekte işlenir.

Phase 2 ile Erosion, Dilation, Opening, Closing ve Morphological Gradient işlemleri; ayarlanabilir kernel, iterations, binary threshold, ön plan ters çevirme, kernel önizlemesi ve Matplotlib karşılaştırma grafiği eklenmiştir.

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

`src/transformations.py` temel algoritmaları, `src/morphology.py` morfolojik algoritmaları, `src/utils.py` doğrulama ve örnek görüntüleri, `components/` arayüz parçalarını, `tests/` otomatik testleri içerir. Gürültü ve renk analiz modülleri sonraki geliştirme aşamalarında eklenecektir.

## Geliştirici

Metehan Günaydın · Mehmet Akif Ersoy Üniversitesi

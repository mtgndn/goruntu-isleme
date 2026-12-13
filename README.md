# PixelLab

PixelLab, Mehmet Akif Ersoy Üniversitesi Bilişim Sistemleri ve Teknolojileri bölümü için geliştirilen interaktif bir temel görüntü işleme stüdyosudur.

## Phase 1

Bu sürümde JPG, JPEG, PNG, BMP ve WEBP yükleme, sentetik örnek görseller, gri tonlama, yeniden boyutlandırma, kırpma, çevirme ve normalizasyon işlemleri bulunur. Görüntüler RGB formatında ve varsayılan olarak bellekte işlenir.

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

`src/transformations.py` algoritmaları, `src/utils.py` doğrulama ve örnek görüntüleri, `components/` arayüz parçalarını, `tests/` otomatik testleri içerir. Morfoloji, gürültü ve renk analiz modülleri sonraki geliştirme aşamalarında eklenecektir.

## Geliştirici

Metehan Günaydın · Mehmet Akif Ersoy Üniversitesi

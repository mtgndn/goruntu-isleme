"""Görüntü yükleme, doğrulama ve örnek görüntü yardımcıları."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 25_000_000


def decode_uploaded_image(data: bytes, filename: str) -> np.ndarray:
    """Yüklenen veriyi doğrular ve RGB NumPy dizisi olarak bellekte açar."""
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Desteklenen formatlar: JPG, JPEG, PNG, BMP ve WEBP.")
    if not data or len(data) > MAX_FILE_BYTES:
        raise ValueError("Dosya boş olamaz ve 20 MB'dan büyük olamaz.")
    try:
        with Image.open(BytesIO(data)) as pil_image:
            pil_image.verify()
        with Image.open(BytesIO(data)) as pil_image:
            if pil_image.width * pil_image.height > MAX_PIXELS:
                raise ValueError("Görüntü boyutu güvenli sınırı aşıyor (25 milyon piksel).")
            return np.array(pil_image.convert("RGB"), dtype=np.uint8)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Görüntü bozuk veya okunamıyor.") from exc


def image_metadata(image: np.ndarray, filename: str = "Bilinmeyen") -> dict[str, object]:
    """Arayüzde gösterilecek görüntü özelliklerini hesaplar."""
    if image.size == 0:
        raise ValueError("Görüntü boş olamaz.")
    channels = 1 if image.ndim == 2 else image.shape[2]
    return {"Dosya adı": filename, "Genişlik": image.shape[1], "Yükseklik": image.shape[0], "Kanal sayısı": channels, "Toplam piksel": image.shape[0] * image.shape[1], "NumPy veri tipi": str(image.dtype), "Minimum piksel": int(np.min(image)), "Maksimum piksel": int(np.max(image)), "Format": Path(filename).suffix.upper().lstrip(".") or "RGB"}


def sample_images() -> dict[str, np.ndarray]:
    """Harici telifli dosya kullanmadan sentetik örnek görüntüler üretir."""
    h, w = 360, 640
    geometric = np.full((h, w, 3), (24, 30, 42), dtype=np.uint8)
    cv2.rectangle(geometric, (55, 55), (245, 270), (99, 102, 241), -1)
    cv2.circle(geometric, (430, 155), 95, (34, 197, 94), -1)
    cv2.line(geometric, (30, 320), (610, 40), (239, 68, 68), 8)
    cv2.putText(geometric, "PIXELLAB", (210, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (241, 245, 249), 2)
    binary = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(binary, (70, 60), (260, 260), 255, -1)
    cv2.circle(binary, (445, 160), 105, 255, -1)
    cv2.line(binary, (40, 315), (600, 315), 255, 12)
    blocks = np.zeros((h, w, 3), dtype=np.uint8)
    blocks[:180, :320] = (220, 50, 47)
    blocks[:180, 320:] = (50, 190, 80)
    blocks[180:, :320] = (45, 100, 220)
    blocks[180:, 320:] = (235, 190, 45)
    return {"Geometrik Şekiller": geometric, "Siyah-Beyaz Şekiller": binary, "RGB Renk Blokları": blocks}

"""Phase 1 temel görüntü dönüşümleri."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Görüntü boş veya geçersiz.")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (3, 4)):
        raise ValueError("Görüntü 2B gri veya 3/4 kanallı olmalıdır.")


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """RGB/BGRA görüntüyü OpenCV ile gri tona dönüştürür."""
    _validate_image(image)
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def resize_image(image: np.ndarray, width: int, height: int, keep_aspect: bool = False, interpolation: int = cv2.INTER_LANCZOS4) -> np.ndarray:
    """Görüntüyü belirtilen boyuta getirir; istenirse en-boy oranını korur."""
    _validate_image(image)
    if width <= 0 or height <= 0:
        raise ValueError("Genişlik ve yükseklik pozitif olmalıdır.")
    if keep_aspect:
        ratio = min(width / image.shape[1], height / image.shape[0])
        width = max(1, round(image.shape[1] * ratio))
        height = max(1, round(image.shape[0] * ratio))
    return cv2.resize(image.copy(), (int(width), int(height)), interpolation=interpolation)


def crop_image(image: np.ndarray, x_start: int, y_start: int, x_end: int, y_end: int) -> np.ndarray:
    """Sınırları doğrulanmış koordinatlarla NumPy slicing yapar."""
    _validate_image(image)
    h, w = image.shape[:2]
    if not (0 <= x_start < x_end <= w and 0 <= y_start < y_end <= h):
        raise ValueError(f"Koordinatlar görüntü sınırları içinde olmalıdır ({w}x{h}).")
    return image[y_start:y_end, x_start:x_end].copy()


def center_crop_percent(image: np.ndarray, percent: int) -> np.ndarray:
    """Görüntünün merkezinden yüzde bazlı kırpma yapar."""
    _validate_image(image)
    if not 1 <= percent <= 99:
        raise ValueError("Kırpma yüzdesi 1 ile 99 arasında olmalıdır.")
    h, w = image.shape[:2]
    new_w, new_h = max(1, round(w * percent / 100)), max(1, round(h * percent / 100))
    x, y = (w - new_w) // 2, (h - new_h) // 2
    return crop_image(image, x, y, x + new_w, y + new_h)


def flip_image(image: np.ndarray, direction: Literal["horizontal", "vertical", "both"]) -> np.ndarray:
    """Görüntüyü cv2.flip ile çevirir.

    NumPy alternatifleri: yatay ``image[:, ::-1]``, dikey ``image[::-1, :]``.
    """
    _validate_image(image)
    codes = {"horizontal": 1, "vertical": 0, "both": -1}
    if direction not in codes:
        raise ValueError("Yön horizontal, vertical veya both olmalıdır.")
    return cv2.flip(image.copy(), codes[direction])


def normalize_image(image: np.ndarray) -> np.ndarray:
    """uint8 görüntüyü float32 ve [0, 1] aralığına dönüştürür."""
    _validate_image(image)
    return image.astype(np.float32) / 255.0

"""Görüntü kalite metrikleri."""

from __future__ import annotations

import math

import numpy as np


def _validate_pair(original: np.ndarray, compared: np.ndarray) -> None:
    if not isinstance(original, np.ndarray) or not isinstance(compared, np.ndarray):
        raise ValueError("Girdiler NumPy ndarray olmalıdır.")
    if original.size == 0 or compared.size == 0 or original.shape != compared.shape:
        raise ValueError("Görüntüler aynı boyut ve kanal yapısına sahip olmalıdır.")


def mse(original: np.ndarray, compared: np.ndarray) -> float:
    """Mean Squared Error değerini hesaplar."""
    _validate_pair(original, compared)
    difference = original.astype(np.float64) - compared.astype(np.float64)
    return float(np.mean(np.square(difference)))


def psnr(original: np.ndarray, compared: np.ndarray, max_pixel: float = 255.0) -> float:
    """MSE sıfırsa sonsuz, aksi halde PSNR değerini döndürür."""
    error = mse(original, compared)
    if error == 0:
        return math.inf
    return float(10 * math.log10((max_pixel**2) / error))


def changed_pixel_count(original: np.ndarray, compared: np.ndarray) -> int:
    """En az bir kanal değeri değişen piksel sayısını verir."""
    _validate_pair(original, compared)
    if original.ndim == 2:
        return int(np.count_nonzero(original != compared))
    return int(np.count_nonzero(np.any(original != compared, axis=2)))


def changed_pixel_percentage(original: np.ndarray, compared: np.ndarray) -> float:
    """Değişen piksel oranını yüzde olarak verir."""
    _validate_pair(original, compared)
    total = original.shape[0] * original.shape[1]
    return float(changed_pixel_count(original, compared) / total * 100)


def image_quality_metrics(original: np.ndarray, compared: np.ndarray) -> dict[str, float | int]:
    """MSE, PSNR ve değişen piksel ölçümlerini tek sözlükte toplar."""
    return {"MSE": mse(original, compared), "PSNR": psnr(original, compared), "Changed Pixels": changed_pixel_count(original, compared), "Changed Percentage": changed_pixel_percentage(original, compared)}

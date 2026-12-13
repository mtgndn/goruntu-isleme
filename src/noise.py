"""PixelLab Phase 3 gürültü üretme ve temizleme algoritmaları."""

from __future__ import annotations

import cv2
import numpy as np

from src.morphology import create_kernel


NOISE_TYPES = ("salt", "pepper", "salt_pepper")


def validate_noise_density(density: float) -> None:
    """Gürültü yoğunluğunu 0-30 yüzde aralığında doğrular."""
    if not 0 <= float(density) <= 0.30:
        raise ValueError("Gürültü yoğunluğu 0 ile 0.30 arasında olmalıdır.")


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Görüntü boş veya geçersiz.")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (3, 4)):
        raise ValueError("Görüntü 2B gri veya 3/4 kanallı olmalıdır.")
    if image.dtype != np.uint8:
        raise ValueError("Gürültü işlemleri uint8 görüntü bekler.")


def _random_mask(shape: tuple[int, ...], density: float, seed: int | None) -> np.ndarray:
    validate_noise_density(density)
    return np.random.default_rng(seed).random(shape[:2]) < density


def add_salt_noise(image: np.ndarray, density: float = 0.05, seed: int | None = None) -> np.ndarray:
    """Seçilen pikselleri 255 yaparak beyaz (salt) gürültü ekler."""
    _validate_image(image)
    result = image.copy()
    mask = _random_mask(image.shape, density, seed)
    result[mask] = 255
    return result


def add_pepper_noise(image: np.ndarray, density: float = 0.05, seed: int | None = None) -> np.ndarray:
    """Seçilen pikselleri 0 yaparak siyah (pepper) gürültü ekler."""
    _validate_image(image)
    result = image.copy()
    mask = _random_mask(image.shape, density, seed)
    result[mask] = 0
    return result


def add_salt_pepper_noise(image: np.ndarray, density: float = 0.05, seed: int | None = None) -> np.ndarray:
    """Piksellerin yarısını 255, yarısını 0 yaparak karma gürültü ekler."""
    _validate_image(image)
    validate_noise_density(density)
    result = image.copy()
    rng = np.random.default_rng(seed)
    random_values = rng.random(image.shape[:2])
    result[random_values < density / 2] = 0
    result[(random_values >= density / 2) & (random_values < density)] = 255
    return result


def add_noise(image: np.ndarray, noise_type: str, density: float = 0.05, seed: int | None = None) -> np.ndarray:
    """Belirtilen gürültü türünü uygular."""
    if noise_type == "salt":
        return add_salt_noise(image, density, seed)
    if noise_type == "pepper":
        return add_pepper_noise(image, density, seed)
    if noise_type == "salt_pepper":
        return add_salt_pepper_noise(image, density, seed)
    raise ValueError("Gürültü türü salt, pepper veya salt_pepper olmalıdır.")


def remove_noise(image: np.ndarray, noise_type: str, kernel_size: int = 5, iterations: int = 1, order: str = "opening_closing") -> np.ndarray:
    """Morfolojik opening/closing ile impuls gürültüsünü azaltır."""
    _validate_image(image)
    if noise_type not in NOISE_TYPES:
        raise ValueError("Geçersiz gürültü türü.")
    if order not in {"opening", "closing", "opening_closing", "closing_opening"}:
        raise ValueError("Geçersiz temizleme sırası.")
    kernel = create_kernel(kernel_size)

    def apply_opening(value: np.ndarray) -> np.ndarray:
        return cv2.morphologyEx(value, cv2.MORPH_OPEN, kernel, iterations=iterations)

    def apply_closing(value: np.ndarray) -> np.ndarray:
        return cv2.morphologyEx(value, cv2.MORPH_CLOSE, kernel, iterations=iterations)

    if noise_type == "salt":
        order = "opening"
    elif noise_type == "pepper":
        order = "closing"
    if image.ndim == 2:
        channels = [image]
    else:
        channels = [image[:, :, index] for index in range(image.shape[2])]
    cleaned = []
    for channel in channels:
        current = channel.copy()
        if order == "opening":
            current = apply_opening(current)
        elif order == "closing":
            current = apply_closing(current)
        elif order == "opening_closing":
            current = apply_closing(apply_opening(current))
        else:
            current = apply_opening(apply_closing(current))
        cleaned.append(current)
    return cleaned[0] if image.ndim == 2 else np.stack(cleaned, axis=2)

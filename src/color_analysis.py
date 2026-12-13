"""RGB tabanlı renk algılama, değiştirme ve istatistik araçları."""

from __future__ import annotations

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np

from src.transformations import to_grayscale


def _as_rgb(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Görüntü boş veya geçersiz.")
    if image.ndim == 2:
        return np.stack([image, image, image], axis=2)
    if image.ndim == 3 and image.shape[2] == 3:
        return image.copy()
    raise ValueError("Renk analizi RGB veya gri görüntü bekler.")


def _validate_color(color: tuple[int, int, int] | list[int]) -> np.ndarray:
    if len(color) != 3 or any(not isinstance(value, (int, np.integer)) or not 0 <= int(value) <= 255 for value in color):
        raise ValueError("RGB renk değerleri 0 ile 255 arasında üç tamsayı olmalıdır.")
    return np.asarray(color, dtype=np.int16)


def color_mask(image: np.ndarray, target_color: tuple[int, int, int], mode: str = "exact", tolerance: int = 0) -> np.ndarray:
    """Exact veya toleranslı RGB maske üretir."""
    rgb = _as_rgb(image)
    target = _validate_color(target_color)
    if mode not in {"exact", "tolerance"}:
        raise ValueError("Renk eşleme modu exact veya tolerance olmalıdır.")
    if not 0 <= tolerance <= 100:
        raise ValueError("Tolerans 0 ile 100 arasında olmalıdır.")
    if mode == "exact":
        return np.all(rgb == target.astype(np.uint8), axis=2)
    difference = np.abs(rgb.astype(np.int16) - target)
    return np.all(difference <= tolerance, axis=2)


def replace_color(image: np.ndarray, target_color: tuple[int, int, int], replacement_color: tuple[int, int, int], mode: str = "exact", tolerance: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Maskeye uyan RGB piksellerini yeni renkle değiştirir."""
    rgb = _as_rgb(image)
    replacement = _validate_color(replacement_color).astype(np.uint8)
    mask = color_mask(rgb, target_color, mode, tolerance)
    result = rgb.copy()
    result[mask] = replacement
    return result, mask


def selective_color(image: np.ndarray, target_color: tuple[int, int, int], mode: str = "exact", tolerance: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Seçilen rengi korur, diğer pikselleri gri tona çevirir."""
    rgb = _as_rgb(image)
    mask = color_mask(rgb, target_color, mode, tolerance)
    gray = to_grayscale(rgb)
    result = np.stack([gray, gray, gray], axis=2)
    result[mask] = rgb[mask]
    return result, mask


def color_statistics(image: np.ndarray, mask: np.ndarray, target_color: tuple[int, int, int]) -> dict[str, int | float | str]:
    """Maske piksel sayısı, oranı ve RGB/HEX bilgisini döndürür."""
    rgb = _as_rgb(image)
    if mask.shape != rgb.shape[:2]:
        raise ValueError("Maske görüntü boyutuyla eşleşmelidir.")
    target = _validate_color(target_color).astype(int)
    count = int(np.count_nonzero(mask))
    total = int(mask.size)
    return {"Detected Pixels": count, "Total Pixels": total, "Coverage Percentage": count / total * 100, "RGB": tuple(target.tolist()), "HEX": "#%02X%02X%02X" % tuple(target.tolist())}


def create_rgb_histogram(image: np.ndarray) -> plt.Figure:
    """RGB kanallarının 0-255 histogramlarını üretir."""
    rgb = _as_rgb(image)
    fig, axis = plt.subplots(figsize=(8, 4))
    for index, color in enumerate(("red", "green", "blue")):
        axis.hist(rgb[:, :, index].ravel(), bins=256, range=(0, 256), color=color, alpha=0.45, label=color.upper())
    axis.set_title("RGB Kanal Histogramı")
    axis.set_xlabel("Piksel değeri")
    axis.set_ylabel("Frekans")
    axis.legend()
    fig.tight_layout()
    return fig


def figure_to_png_bytes(figure: plt.Figure) -> bytes:
    """Histogram figürünü PNG bytes olarak döndürür ve kapatır."""
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    return buffer.getvalue()

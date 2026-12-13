"""PixelLab Phase 2 morfolojik görüntü işleme algoritmaları.

Morfolojik işlemler gri tonlu veya eşiklenmiş binary görüntüler üzerinde
çalışır. OpenCV görüntüleri BGR beklediği için burada yalnızca tek kanallı
görüntü üretilir; RGB görüntüler önce gri tona çevrilir.
"""

from __future__ import annotations

from io import BytesIO

import cv2
import matplotlib.pyplot as plt
import numpy as np


ALLOWED_KERNEL_SIZES = (3, 5, 7, 9, 11)


def validate_morphology_parameters(kernel_size: int = 5, iterations: int = 1) -> None:
    """Kernel ve tekrar sayısını doğrular."""
    if kernel_size not in ALLOWED_KERNEL_SIZES:
        raise ValueError("Kernel boyutu 3, 5, 7, 9 veya 11 olmalıdır.")
    if not isinstance(iterations, (int, np.integer)) or not 1 <= iterations <= 10:
        raise ValueError("Iterations değeri 1 ile 10 arasında olmalıdır.")


def create_kernel(kernel_size: int = 5) -> np.ndarray:
    """Varsayılanı 5x5 olan uint8 kare kernel oluşturur."""
    validate_morphology_parameters(kernel_size, 1)
    return np.ones((kernel_size, kernel_size), dtype=np.uint8)


def prepare_morphology_input(
    image: np.ndarray,
    mode: str = "grayscale",
    threshold: int = 127,
    invert: bool = False,
) -> np.ndarray:
    """Girdiyi gri tonlu veya binary morfoloji formatına dönüştürür."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Görüntü boş veya geçersiz.")
    if image.ndim == 2:
        gray = image.copy()
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        code = cv2.COLOR_RGB2GRAY if image.shape[2] == 3 else cv2.COLOR_RGBA2GRAY
        gray = cv2.cvtColor(image, code)
    else:
        raise ValueError("Görüntü 2B gri veya 3/4 kanallı olmalıdır.")
    if mode not in {"grayscale", "binary"}:
        raise ValueError("İşleme modu grayscale veya binary olmalıdır.")
    if not 0 <= threshold <= 255:
        raise ValueError("Eşik değeri 0 ile 255 arasında olmalıdır.")
    if mode == "binary":
        threshold_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        _, gray = cv2.threshold(gray, threshold, 255, threshold_type)
    return gray


def _run(
    image: np.ndarray,
    operation: str,
    kernel_size: int = 5,
    iterations: int = 1,
    mode: str = "grayscale",
    threshold: int = 127,
    invert: bool = False,
) -> np.ndarray:
    validate_morphology_parameters(kernel_size, iterations)
    prepared = prepare_morphology_input(image, mode, threshold, invert)
    kernel = create_kernel(kernel_size)
    if operation == "erosion":
        return cv2.erode(prepared, kernel, iterations=iterations)
    if operation == "dilation":
        return cv2.dilate(prepared, kernel, iterations=iterations)
    if operation == "opening":
        return cv2.morphologyEx(prepared, cv2.MORPH_OPEN, kernel, iterations=iterations)
    if operation == "closing":
        return cv2.morphologyEx(prepared, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    if operation == "gradient":
        return cv2.morphologyEx(prepared, cv2.MORPH_GRADIENT, kernel, iterations=iterations)
    raise ValueError("Geçersiz morfolojik işlem.")


def erosion(image: np.ndarray, kernel_size: int = 5, iterations: int = 1, mode: str = "grayscale", threshold: int = 127, invert: bool = False) -> np.ndarray:
    """Beyaz ön planı küçültür (Erosion)."""
    return _run(image, "erosion", kernel_size, iterations, mode, threshold, invert)


def dilation(image: np.ndarray, kernel_size: int = 5, iterations: int = 1, mode: str = "grayscale", threshold: int = 127, invert: bool = False) -> np.ndarray:
    """Beyaz ön planı genişletir (Dilation)."""
    return _run(image, "dilation", kernel_size, iterations, mode, threshold, invert)


def opening(image: np.ndarray, kernel_size: int = 5, iterations: int = 1, mode: str = "grayscale", threshold: int = 127, invert: bool = False) -> np.ndarray:
    """Erosion ardından dilation uygulayarak küçük beyaz gürültüyü azaltır."""
    return _run(image, "opening", kernel_size, iterations, mode, threshold, invert)


def closing(image: np.ndarray, kernel_size: int = 5, iterations: int = 1, mode: str = "grayscale", threshold: int = 127, invert: bool = False) -> np.ndarray:
    """Dilation ardından erosion uygulayarak küçük siyah boşlukları doldurur."""
    return _run(image, "closing", kernel_size, iterations, mode, threshold, invert)


def morphological_gradient(image: np.ndarray, kernel_size: int = 5, iterations: int = 1, mode: str = "grayscale", threshold: int = 127, invert: bool = False) -> np.ndarray:
    """Dilation ve erosion arasındaki fark olan sınır görüntüsünü üretir."""
    return _run(image, "gradient", kernel_size, iterations, mode, threshold, invert)


def morphology_results(image: np.ndarray, kernel_size: int = 5, iterations: int = 1, mode: str = "grayscale", threshold: int = 127, invert: bool = False) -> dict[str, np.ndarray]:
    """Karşılaştırma için orijinal ve beş morfolojik sonucu döndürür."""
    original = prepare_morphology_input(image, mode, threshold, invert)
    return {
        "Original Image": original,
        "Erosion": erosion(image, kernel_size, iterations, mode, threshold, invert),
        "Dilation": dilation(image, kernel_size, iterations, mode, threshold, invert),
        "Opening": opening(image, kernel_size, iterations, mode, threshold, invert),
        "Closing": closing(image, kernel_size, iterations, mode, threshold, invert),
        "Gradient": morphological_gradient(image, kernel_size, iterations, mode, threshold, invert),
    }


def create_comparison_figure(results: dict[str, np.ndarray]) -> plt.Figure:
    """Altı sonucu Matplotlib subplot düzeninde görselleştirir."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, (title, result) in zip(axes.ravel(), results.items()):
        axis.imshow(result, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title)
        axis.axis("off")
    fig.tight_layout()
    return fig


def figure_to_png_bytes(figure: plt.Figure) -> bytes:
    """Karşılaştırma figürünü indirilebilir PNG bytes verisine çevirir."""
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    return buffer.getvalue()

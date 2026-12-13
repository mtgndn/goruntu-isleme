import math
import numpy as np
import pytest

from src.metrics import changed_pixel_count, changed_pixel_percentage, mse, psnr


def test_metrics_for_identical_images():
    image = np.zeros((2, 2), dtype=np.uint8)
    assert mse(image, image) == 0
    assert math.isinf(psnr(image, image))
    assert changed_pixel_count(image, image) == 0
    assert changed_pixel_percentage(image, image) == 0


def test_metrics_for_known_difference():
    first = np.zeros((2, 2), dtype=np.uint8)
    second = np.array([[0, 0], [0, 10]], dtype=np.uint8)
    assert mse(first, second) == 25
    assert changed_pixel_count(first, second) == 1
    assert changed_pixel_percentage(first, second) == 25
    assert psnr(first, second) > 0


def test_metrics_reject_mismatched_shapes():
    with pytest.raises(ValueError):
        mse(np.zeros((2, 2)), np.zeros((2, 3)))

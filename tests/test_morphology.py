import numpy as np
import pytest

from src.morphology import (
    closing,
    create_kernel,
    dilation,
    erosion,
    morphological_gradient,
    opening,
    prepare_morphology_input,
)


@pytest.fixture
def binary_image():
    image = np.zeros((31, 31), dtype=np.uint8)
    image[8:23, 8:23] = 255
    return image


def test_kernel_is_expected_uint8_matrix():
    kernel = create_kernel()
    assert kernel.shape == (5, 5)
    assert kernel.dtype == np.uint8
    assert np.all(kernel == 1)


def test_erosion_does_not_increase_white_pixels(binary_image):
    result = erosion(binary_image, 3, 1, "binary")
    assert np.count_nonzero(result == 255) <= np.count_nonzero(binary_image == 255)


def test_dilation_does_not_decrease_white_pixels(binary_image):
    result = dilation(binary_image, 3, 1, "binary")
    assert np.count_nonzero(result == 255) >= np.count_nonzero(binary_image == 255)


def test_opening_removes_small_white_point():
    image = np.zeros((21, 21), dtype=np.uint8)
    image[10, 10] = 255
    result = opening(image, 3, 1, "binary")
    assert np.count_nonzero(result) == 0


def test_closing_fills_small_black_hole():
    image = np.full((21, 21), 255, dtype=np.uint8)
    image[10, 10] = 0
    result = closing(image, 3, 1, "binary")
    assert result[10, 10] == 255


def test_gradient_contains_object_boundary(binary_image):
    result = morphological_gradient(binary_image, 3, 1, "binary")
    assert np.count_nonzero(result) > 0
    assert result[15, 15] == 0


def test_binary_threshold_and_inversion():
    image = np.array([[0, 100, 200]], dtype=np.uint8)
    normal = prepare_morphology_input(image, "binary", 127)
    inverted = prepare_morphology_input(image, "binary", 127, True)
    assert np.array_equal(normal, [[0, 0, 255]])
    assert np.array_equal(inverted, [[255, 255, 0]])


@pytest.mark.parametrize("kwargs", [{"kernel_size": 1}, {"kernel_size": 4}, {"kernel_size": 13}, {"iterations": 0}, {"iterations": 11}])
def test_invalid_morphology_parameters_are_rejected(binary_image, kwargs):
    with pytest.raises(ValueError):
        erosion(binary_image, **kwargs)

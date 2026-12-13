import numpy as np
import pytest

from src.transformations import crop_image, flip_image, normalize_image, resize_image, to_grayscale


@pytest.fixture
def color_image():
    return np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)


def test_grayscale_shape_and_channels(color_image):
    result = to_grayscale(color_image)
    assert result.shape == (4, 5)
    assert result.dtype == np.uint8


def test_grayscale_is_safe_for_gray_input():
    image = np.zeros((4, 5), dtype=np.uint8)
    assert np.array_equal(to_grayscale(image), image)


def test_resize_output_dimensions(color_image):
    assert resize_image(color_image, 10, 8).shape == (8, 10, 3)


def test_crop_output_dimensions(color_image):
    assert crop_image(color_image, 1, 1, 4, 3).shape == (2, 3, 3)


def test_flip_horizontal(color_image):
    assert np.array_equal(flip_image(color_image, "horizontal"), color_image[:, ::-1])


def test_normalization_type_and_range(color_image):
    result = normalize_image(color_image)
    assert result.dtype == np.float32
    assert 0 <= result.min() <= result.max() <= 1


def test_original_is_not_modified(color_image):
    original = color_image.copy()
    resize_image(color_image, 2, 2)
    crop_image(color_image, 0, 0, 2, 2)
    flip_image(color_image, "vertical")
    normalize_image(color_image)
    assert np.array_equal(color_image, original)


@pytest.mark.parametrize("operation", [lambda image: resize_image(image, 0, 2), lambda image: crop_image(image, 0, 0, 99, 2), lambda image: flip_image(image, "diagonal")])
def test_invalid_parameters_are_rejected(operation, color_image):
    with pytest.raises(ValueError):
        operation(color_image)

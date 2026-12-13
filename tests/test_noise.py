import numpy as np
import pytest

from src.noise import add_noise, add_salt_noise, remove_noise, validate_noise_density


def test_same_seed_produces_same_noise():
    image = np.full((30, 30, 3), 100, dtype=np.uint8)
    assert np.array_equal(add_salt_noise(image, 0.2, 42), add_salt_noise(image, 0.2, 42))


def test_noise_changes_expected_values_without_mutating_original():
    image = np.full((20, 20), 100, dtype=np.uint8)
    result = add_noise(image, "salt", 0.3, 7)
    assert np.array_equal(image, np.full((20, 20), 100, dtype=np.uint8))
    assert np.all(result[result == 255] == 255)
    assert np.count_nonzero(result == 255) > 0


@pytest.mark.parametrize("density", [-0.1, 0.31])
def test_noise_density_is_validated(density):
    with pytest.raises(ValueError):
        validate_noise_density(density)


def test_noise_removal_keeps_shape():
    image = np.full((20, 20, 3), 100, dtype=np.uint8)
    noisy = add_noise(image, "salt_pepper", 0.2, 5)
    assert remove_noise(noisy, "salt_pepper", 3, 1).shape == image.shape

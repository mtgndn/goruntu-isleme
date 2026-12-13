import numpy as np
import pytest

from src.color_analysis import color_mask, color_statistics, replace_color, selective_color


@pytest.fixture
def colors():
    return np.array([[[255, 0, 0], [250, 5, 0]], [[0, 255, 0], [0, 0, 255]]], dtype=np.uint8)


def test_exact_rgb_match(colors):
    mask = color_mask(colors, (255, 0, 0), "exact")
    assert np.array_equal(mask, [[True, False], [False, False]])


def test_tolerance_match_avoids_uint8_overflow(colors):
    mask = color_mask(colors, (255, 0, 0), "tolerance", 10)
    assert mask[0, 0] and mask[0, 1]
    assert not mask[1, 0]


def test_color_replacement_and_original_preservation(colors):
    result, mask = replace_color(colors, (255, 0, 0), (10, 20, 30), "exact")
    assert np.array_equal(result[0, 0], [10, 20, 30])
    assert np.array_equal(colors[0, 0], [255, 0, 0])
    assert mask.sum() == 1


def test_selective_color_grays_non_matching_pixels(colors):
    result, mask = selective_color(colors, (255, 0, 0), "exact")
    assert np.array_equal(result[0, 0], colors[0, 0])
    assert result[1, 0, 0] == result[1, 0, 1] == result[1, 0, 2]
    assert mask.sum() == 1


def test_color_statistics(colors):
    mask = color_mask(colors, (255, 0, 0))
    stats = color_statistics(colors, mask, (255, 0, 0))
    assert stats["Detected Pixels"] == 1
    assert stats["Coverage Percentage"] == 25
    assert stats["HEX"] == "#FF0000"


def test_invalid_tolerance_rejected(colors):
    with pytest.raises(ValueError):
        color_mask(colors, (255, 0, 0), "tolerance", 101)

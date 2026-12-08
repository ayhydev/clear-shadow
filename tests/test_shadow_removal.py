import numpy as np
import pytest

from backend.services.shadow_removal import remove_shadow


@pytest.mark.parametrize("value,status", [(0, "no_shadow"), (255, "no_reference")])
def test_missing_region_keeps_original(value, status):
    image = np.full((3, 4, 3), [8, 30, 99], dtype=np.uint8)
    result, reason = remove_shadow(image, np.full((3, 4), value))
    np.testing.assert_array_equal(result, image)
    assert reason == status


def test_constant_shadow_uses_reference_brightness():
    image = np.array([[[20, 20, 20], [98, 98, 98]]], dtype=np.uint8)
    result, status = remove_shadow(image, np.array([[1, 0]]))
    assert status == "corrected"
    np.testing.assert_array_equal(result[0, 1], image[0, 1])
    assert result.shape == image.shape

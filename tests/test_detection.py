import numpy as np
import pytest

from backend.models.loader import CHECKPOINT, load_model_for_inference
from backend.services.preprocessing import preprocess_rgb
from backend.services.shadow_detection import binary_mask, guided_refine, predict_prob


def test_preprocessing_preserves_rgb_order():
    red = np.full((7, 11, 3), [255, 0, 0], dtype=np.uint8)
    tensor = preprocess_rgb(red, 16)
    assert tensor.shape == (1, 3, 16, 16)
    expected = [(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225]
    np.testing.assert_allclose(tensor[0, :, 0, 0].numpy(), expected, rtol=1e-6)


def test_threshold_excludes_equal_probability():
    prob = np.array([[0.09, 0.1, 0.11]], dtype=np.float32)
    np.testing.assert_array_equal(binary_mask(prob, 0.1), [[0, 0, 1]])


def test_refinement_preserves_constant_probability():
    image = np.zeros((11, 17, 3), dtype=np.uint8)
    prob = np.full(image.shape[:2], 0.4, dtype=np.float32)
    np.testing.assert_allclose(guided_refine(image, prob), prob)


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="Local STNet checkpoint missing")
def test_checkpoint_inference():
    model, size = load_model_for_inference()
    assert not model.training
    assert model is load_model_for_inference()[0]
    image = np.zeros((23, 31, 3), dtype=np.uint8)
    prob = predict_prob(model, image, size, flip_tta=True)
    assert prob.shape == image.shape[:2]
    assert np.all((prob >= 0) & (prob <= 1))

import cv2

from backend.services.shadow_detection import binary_mask, guided_refine, predict_prob
from backend.services.shadow_removal import remove_shadow


def process_image(image_bgr, model, size, threshold=0.1, refine=False, flip_tta=False):
    """Use the notebook upload example's threshold and return display-ready images."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    probability = predict_prob(model, image_rgb, size, flip_tta)
    if refine:
        probability = guided_refine(image_rgb, probability)
    mask = binary_mask(probability, threshold)
    corrected, status = remove_shadow(image_bgr, mask)
    return mask * 255, corrected, status

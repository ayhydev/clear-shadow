import cv2
import numpy as np


def match_luminance(channel, shadow):
    values = channel[shadow].astype(np.float32)
    reference = channel[~shadow]
    deviation = values.std()
    if deviation < 1e-6:
        matched = np.full_like(values, reference.mean())
    else:
        matched = (values - values.mean()) * (reference.std() / deviation)
        matched += reference.mean()
    result = channel.copy()
    result[shadow] = np.clip(matched, 0, 255).astype(np.uint8)
    return result


def match_chrominance(channel, shadow):
    values = channel[shadow]
    reference = channel[~shadow]
    shadow_cdf = np.bincount(values, minlength=256).cumsum() / values.size
    reference_cdf = np.bincount(reference, minlength=256).cumsum() / reference.size
    mapping = np.interp(shadow_cdf, reference_cdf, np.arange(256))
    result = channel.copy()
    result[shadow] = mapping[values].astype(np.uint8)
    return result


def remove_shadow(image_bgr, mask):
    """Correct shadow pixels using the non-shadow region as the reference."""
    shadow = mask != 0
    if not shadow.any():
        return image_bgr.copy(), "no_shadow"
    if shadow.all():
        return image_bgr.copy(), "no_reference"
    y, cr, cb = cv2.split(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb))
    corrected = cv2.merge([
        match_luminance(y, shadow),
        match_chrominance(cr, shadow),
        match_chrominance(cb, shadow),
    ])
    return cv2.cvtColor(corrected, cv2.COLOR_YCrCb2BGR), "corrected"

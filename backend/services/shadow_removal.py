import cv2
import numpy as np


def color_matching(source, reference, source_mask, reference_mask):
    """Samakan statistik kecerahan area bayangan dengan area referensi, seperti di notebook."""
    source_values = source[source_mask]
    reference_values = reference[reference_mask]

    mean_source = np.mean(source_values)
    std_source = np.std(source_values)
    mean_reference = np.mean(reference_values)
    std_reference = np.std(reference_values)

    if std_source < 1e-6:
        matched = np.full_like(source_values, mean_reference)
    else:
        matched = (
            (source_values - mean_source)
            * (std_reference / std_source)
            + mean_reference
        )

    result = source.copy()
    result[source_mask] = np.clip(matched, 0, 255)
    return result


def histogram_matching(source, reference, shadow_mask, reference_mask):
    """Cocokkan kanal warna memakai pemetaan CDF 256 tingkat dari notebook."""
    shadow_values = source[shadow_mask]
    reference_values = reference[reference_mask]

    shadow_histogram, _ = np.histogram(
        shadow_values, bins=256, range=(0, 256)
    )
    reference_histogram, _ = np.histogram(
        reference_values, bins=256, range=(0, 256)
    )

    shadow_cdf = np.cumsum(shadow_histogram) / np.sum(shadow_histogram)
    reference_cdf = np.cumsum(reference_histogram) / np.sum(reference_histogram)
    mapping = np.interp(shadow_cdf, reference_cdf, np.arange(256))

    matched_values = np.clip(
        mapping[source.astype(np.uint8)], 0, 255
    ).astype(np.uint8)
    result = source.copy()
    result[shadow_mask] = matched_values[shadow_mask]
    result[reference_mask] = reference_values
    return result


def remove_shadow(image_bgr, mask):
    """Koreksi piksel bayangan dengan area tanpa bayangan sebagai referensi."""
    shadow_mask = mask != 0
    reference_mask = ~shadow_mask

    if not shadow_mask.any():
        return image_bgr.copy(), "no_shadow"
    if not reference_mask.any():
        return image_bgr.copy(), "no_reference"

    y, cr, cb = cv2.split(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb))

    y_new = y.copy().astype(np.float32)
    y_new = color_matching(y_new, y, shadow_mask, reference_mask)
    y_new = y_new.astype(np.uint8)

    cr_new = histogram_matching(cr, cr, shadow_mask, reference_mask)
    cb_new = histogram_matching(cb, cb, shadow_mask, reference_mask)

    matched_ycrcb = cv2.merge([y_new, cr_new, cb_new])
    matched_image = cv2.cvtColor(matched_ycrcb, cv2.COLOR_YCrCb2BGR)
    return matched_image, "corrected"

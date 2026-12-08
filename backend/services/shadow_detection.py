import cv2
import numpy as np
import torch
from torch.nn import functional as F

from backend.services.preprocessing import preprocess_rgb


@torch.no_grad()
def predict_prob(model, image_rgb, size, flip_tta=False):
    """Kembalikan probabilitas bayangan dengan ukuran gambar semula."""
    device = next(model.parameters()).device
    tensor = preprocess_rgb(image_rgb, size).to(device)
    with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
        prob = torch.sigmoid(model(tensor)["final"].float())
        if flip_tta:
            flipped = model(tensor.flip(-1))["final"].float()
            prob = 0.5 * (prob + torch.sigmoid(flipped).flip(-1))
    prob = F.interpolate(prob, image_rgb.shape[:2], mode="bilinear", align_corners=False)
    return prob[0, 0].cpu().numpy()


def guided_refine(image_rgb, prob, radius=8, eps=1e-3):
    """Perhalus peta probabilitas memakai kontras lokal pada gambar grayscale."""
    guide = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    prob = prob.astype(np.float32)
    width = 2 * radius + 1

    def local_mean(values):
        return cv2.boxFilter(values, -1, (width, width))

    mean_guide = local_mean(guide)
    mean_prob = local_mean(prob)
    covariance = local_mean(guide * prob) - mean_guide * mean_prob
    variance = local_mean(guide * guide) - mean_guide * mean_guide
    slope = covariance / (variance + eps)
    intercept = mean_prob - slope * mean_guide
    return np.clip(local_mean(slope) * guide + local_mean(intercept), 0, 1)


def binary_mask(prob, threshold=0.5):
    """Beri nilai 1 untuk piksel bayangan dan 0 untuk piksel referensi."""
    return (prob > threshold).astype(np.uint8)

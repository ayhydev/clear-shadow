import cv2
import numpy as np
import torch


def preprocess_rgb(image: np.ndarray, size: int) -> torch.Tensor:
    """Resize an RGB byte image and normalize each channel for STNet."""
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)

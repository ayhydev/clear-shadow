import cv2
import torch


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalize_img(image):
    """Normalize an RGB tensor in the 0..1 range with ImageNet statistics."""
    return (image - IMAGENET_MEAN.to(image)) / IMAGENET_STD.to(image)


def preprocess_rgb(image, size):
    """Resize an RGB image, convert it to a tensor, and normalize it."""
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return normalize_img(tensor)

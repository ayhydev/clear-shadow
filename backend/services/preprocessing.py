import cv2
import torch


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalize_img(image):
    """Normalisasi tensor RGB bernilai 0 sampai 1 dengan statistik ImageNet."""
    return (image - IMAGENET_MEAN.to(image)) / IMAGENET_STD.to(image)


def preprocess_rgb(image, size):
    """Ubah ukuran gambar RGB, konversi ke tensor, lalu normalisasi."""
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return normalize_img(tensor)

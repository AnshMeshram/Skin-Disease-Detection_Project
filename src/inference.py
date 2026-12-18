"""Shared classification contract without data loaders or plotting dependencies."""

DISEASE_CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
CLASS_NAMES = DISEASE_CLASSES + ["Healthy"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def validation_tensor(rgb, size):
    """Match A.Resize, A.Normalize and ToTensorV2 on uint8 RGB inputs."""
    import cv2
    import numpy as np
    import torch

    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    # Keep the float32 operation order of Albumentations' uint8 lookup table.
    mean = np.asarray(MEAN, dtype=np.float32) * 255
    scale = np.reciprocal(np.asarray(STD, dtype=np.float32) * 255)
    normalized = (resized - mean) * scale
    return torch.from_numpy(normalized.transpose(2, 0, 1))

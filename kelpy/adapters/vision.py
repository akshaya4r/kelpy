"""Images -> FeatureFrame via a frozen pretrained backbone.

The engine never sees pixels, only embeddings, which is what makes it
modality-agnostic. Requires ``pip install 'kelpy[vision]'`` (torch, torchvision).
"""

from __future__ import annotations

import numpy as np

from ..engine.frame import FeatureFrame, Group


def best_device() -> str:
    import torch

    if torch.backends.mps.is_available():  # Apple Silicon
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class ResNetEmbedder:
    """ImageNet-pretrained ResNet-18 with the classifier removed (512-d output)."""

    def __init__(self, device: str | None = None, image_size: int = 224, batch_size: int = 256):
        import torch
        import torchvision

        self.torch = torch
        self.device = device or best_device()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        model = torchvision.models.resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        self.model = model.eval().to(self.device)
        self.image_size = image_size
        self.batch_size = batch_size
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def __call__(self, images_uint8_nhwc: np.ndarray) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(images_uint8_nhwc), self.batch_size):
                x = torch.from_numpy(images_uint8_nhwc[i : i + self.batch_size]).to(self.device)
                x = x.permute(0, 3, 1, 2).float() / 255.0
                x = torch.nn.functional.interpolate(x, size=self.image_size, mode="bilinear", align_corners=False)
                x = (x - self.mean) / self.std
                out.append(self.model(x).cpu().numpy())
        return np.concatenate(out)


def embeddings_to_frame(emb: np.ndarray, name: str = "image") -> FeatureFrame:
    return FeatureFrame({name: Group("embedding", emb)})

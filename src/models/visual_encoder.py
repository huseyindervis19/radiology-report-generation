from __future__ import annotations

import torch
from torch import nn
from torchvision.models import DenseNet121_Weights, densenet121


class DenseNet121VisualEncoder(nn.Module):
    """DenseNet121 visual feature extractor that preserves spatial feature maps."""

    def __init__(self, pretrained: bool = True, freeze_encoder: bool = False) -> None:
        super().__init__()
        weights = DenseNet121_Weights.DEFAULT if pretrained else None
        backbone = densenet121(weights=weights)
        self.features = backbone.features
        self.out_channels = 1024
        self.pretrained = pretrained
        self.freeze_encoder = freeze_encoder

        if freeze_encoder:
            self.freeze()

    def freeze(self) -> None:
        for parameter in self.features.parameters():
            parameter.requires_grad = False
        self.freeze_encoder = True

    def unfreeze(self) -> None:
        for parameter in self.features.parameters():
            parameter.requires_grad = True
        self.freeze_encoder = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError(f"Expected images with shape [B, C, H, W], got {tuple(images.shape)}")
        if images.shape[1] != 3:
            raise ValueError(f"Expected 3 image channels, got {images.shape[1]}")

        features = self.features(images)
        features = torch.relu(features)

        if features.ndim != 4:
            raise RuntimeError(f"Expected visual features [B, C, H, W], got {tuple(features.shape)}")
        if features.shape[1] != self.out_channels:
            raise RuntimeError(f"Expected {self.out_channels} feature channels, got {features.shape[1]}")
        return features


def create_visual_encoder(pretrained: bool = True, freeze_encoder: bool = False) -> DenseNet121VisualEncoder:
    return DenseNet121VisualEncoder(pretrained=pretrained, freeze_encoder=freeze_encoder)

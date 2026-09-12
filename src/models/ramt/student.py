from __future__ import annotations

import torch
from torch import nn

from src.models.ghfe.ghfe import GHFEOutput


class RAMTStudent(nn.Module):
    """Trainable RAMT student wrapper around a report generation model."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    @property
    def encoder(self) -> nn.Module:
        return self.model.encoder

    @property
    def decoder(self) -> nn.Module:
        return self.model.decoder

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(images=images, input_ids=input_ids)

    def extract_features(self, images: torch.Tensor) -> GHFEOutput:
        if not hasattr(self.model, "extract_features"):
            raise RuntimeError("Wrapped student model does not expose extract_features().")
        return self.model.extract_features(images)

    @torch.no_grad()
    def generate(self, images: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
        return self.model.generate(images=images, max_length=max_length)


def create_student(model: nn.Module) -> RAMTStudent:
    return RAMTStudent(model=model)

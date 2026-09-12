from __future__ import annotations

import copy

import torch
from torch import nn

from src.models.ghfe.ghfe import GHFEOutput


class RAMTTeacher(nn.Module):
    """Frozen no-grad teacher wrapper for Mean Teacher training."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.freeze()

    @property
    def encoder(self) -> nn.Module:
        return self.model.encoder

    @property
    def decoder(self) -> nn.Module:
        return self.model.decoder

    def freeze(self) -> None:
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        return self.model(images=images, input_ids=input_ids)

    @torch.no_grad()
    def extract_features(self, images: torch.Tensor) -> GHFEOutput:
        if not hasattr(self.model, "extract_features"):
            raise RuntimeError("Wrapped teacher model does not expose extract_features().")
        self.model.eval()
        return self.model.extract_features(images)

    @torch.no_grad()
    def generate(self, images: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
        self.model.eval()
        return self.model.generate(images=images, max_length=max_length)


def create_teacher_from_student(student: nn.Module) -> RAMTTeacher:
    source_model = student.model if hasattr(student, "model") else student
    teacher = RAMTTeacher(copy.deepcopy(source_model))
    teacher.freeze()
    return teacher

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


FEATURE_CONSISTENCY_MODES = {"mse", "correlation"}


@dataclass(frozen=True)
class FeatureConsistencyConfig:
    mode: str = "mse"
    weight: float = 1.0
    normalize: bool = True
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.mode not in FEATURE_CONSISTENCY_MODES:
            raise ValueError(f"Unsupported feature consistency mode: {self.mode}")
        if self.weight < 0.0:
            raise ValueError(f"weight must be non-negative, got {self.weight}")
        if self.eps <= 0.0:
            raise ValueError(f"eps must be positive, got {self.eps}")


def validate_feature_consistency_inputs(student_features: torch.Tensor, teacher_features: torch.Tensor) -> None:
    if student_features.ndim != 4:
        raise ValueError(f"Expected student_features [B, C, H, W], got {tuple(student_features.shape)}")
    if teacher_features.shape != student_features.shape:
        raise ValueError(
            "Teacher/student feature shape mismatch: "
            f"student={tuple(student_features.shape)}, teacher={tuple(teacher_features.shape)}"
        )


def normalize_feature_map(features: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if features.ndim != 4:
        raise ValueError(f"Expected features [B, C, H, W], got {tuple(features.shape)}")
    mean = features.mean(dim=(2, 3), keepdim=True)
    variance = features.var(dim=(2, 3), keepdim=True, unbiased=False)
    return (features - mean) / torch.sqrt(variance + eps)


def mse_feature_consistency(
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
    normalize: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """MVP Li: direct MSE between student and detached teacher feature maps."""
    validate_feature_consistency_inputs(student_features, teacher_features)
    teacher_features = teacher_features.detach()
    if normalize:
        student_features = normalize_feature_map(student_features, eps=eps)
        teacher_features = normalize_feature_map(teacher_features, eps=eps)
    return F.mse_loss(student_features, teacher_features)


def gram_correlation(features: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Paper-like sample correlation representation from spatial feature tokens."""
    if features.ndim != 4:
        raise ValueError(f"Expected features [B, C, H, W], got {tuple(features.shape)}")
    tokens = features.flatten(2)
    tokens = tokens - tokens.mean(dim=2, keepdim=True)
    tokens = F.normalize(tokens, p=2, dim=2, eps=eps)
    return torch.matmul(tokens, tokens.transpose(1, 2))


def correlation_feature_consistency(
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
    normalize: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Paper-like Li: MSE between channel correlation/Gram representations."""
    validate_feature_consistency_inputs(student_features, teacher_features)
    teacher_features = teacher_features.detach()
    if normalize:
        student_features = normalize_feature_map(student_features, eps=eps)
        teacher_features = normalize_feature_map(teacher_features, eps=eps)
    student_corr = gram_correlation(student_features, eps=eps)
    teacher_corr = gram_correlation(teacher_features, eps=eps)
    return F.mse_loss(student_corr, teacher_corr)


def feature_consistency(
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
    mode: str = "mse",
    normalize: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    FeatureConsistencyConfig(mode=mode, normalize=normalize, eps=eps)
    if mode == "mse":
        return mse_feature_consistency(student_features, teacher_features, normalize=normalize, eps=eps)
    return correlation_feature_consistency(student_features, teacher_features, normalize=normalize, eps=eps)


class FeatureConsistencyLoss(torch.nn.Module):
    def __init__(self, mode: str = "mse", weight: float = 1.0, normalize: bool = True, eps: float = 1e-6) -> None:
        super().__init__()
        self.config = FeatureConsistencyConfig(mode=mode, weight=weight, normalize=normalize, eps=eps)

    def forward(self, student_features: torch.Tensor, teacher_features: torch.Tensor) -> torch.Tensor:
        loss = feature_consistency(
            student_features=student_features,
            teacher_features=teacher_features,
            mode=self.config.mode,
            normalize=self.config.normalize,
            eps=self.config.eps,
        )
        return loss * self.config.weight

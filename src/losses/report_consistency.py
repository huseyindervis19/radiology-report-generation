from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ReportConsistencyConfig:
    weight: float = 1.0
    temperature: float = 1.0
    reduction: str = "mean"

    def __post_init__(self) -> None:
        if self.weight < 0.0:
            raise ValueError(f"weight must be non-negative, got {self.weight}")
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {self.temperature}")
        if self.reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Unsupported reduction: {self.reduction}")


def validate_report_consistency_inputs(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    pad_mask: torch.Tensor | None = None,
    sample_mask: torch.Tensor | None = None,
) -> None:
    if student_logits.ndim != 3:
        raise ValueError(f"Expected student_logits [B, L, V], got {tuple(student_logits.shape)}")
    if teacher_logits.shape != student_logits.shape:
        raise ValueError(
            "Teacher/student logits shape mismatch: "
            f"student={tuple(student_logits.shape)}, teacher={tuple(teacher_logits.shape)}"
        )
    if pad_mask is not None and pad_mask.shape != student_logits.shape[:2]:
        raise ValueError(f"Expected pad_mask [B, L], got {tuple(pad_mask.shape)}")
    if sample_mask is not None and sample_mask.shape != student_logits.shape[:1]:
        raise ValueError(f"Expected sample_mask [B], got {tuple(sample_mask.shape)}")


def report_consistency_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    pad_mask: torch.Tensor | None = None,
    sample_mask: torch.Tensor | None = None,
    temperature: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """KL consistency loss between student and teacher token distributions.

    The teacher side is detached inside this function, so backward can only flow
    through student logits. `pad_mask=True` marks valid token positions.
    `sample_mask=True` marks examples included in the consistency term.
    """
    ReportConsistencyConfig(temperature=temperature, reduction=reduction)
    validate_report_consistency_inputs(student_logits, teacher_logits, pad_mask=pad_mask, sample_mask=sample_mask)
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits.detach() / temperature, dim=-1)
    token_kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
    token_kl = token_kl * (temperature**2)

    valid_mask = torch.ones_like(token_kl, dtype=torch.bool)
    if pad_mask is not None:
        valid_mask = valid_mask & pad_mask.to(device=token_kl.device, dtype=torch.bool)
    if sample_mask is not None:
        valid_mask = valid_mask & sample_mask.to(device=token_kl.device, dtype=torch.bool).unsqueeze(1)

    masked_loss = token_kl.masked_fill(~valid_mask, 0.0)
    if reduction == "none":
        return masked_loss
    if reduction == "sum":
        return masked_loss.sum()
    denominator = valid_mask.sum().clamp_min(1).to(dtype=masked_loss.dtype)
    return masked_loss.sum() / denominator


class ReportConsistencyLoss(torch.nn.Module):
    def __init__(self, weight: float = 1.0, temperature: float = 1.0, reduction: str = "mean") -> None:
        super().__init__()
        self.config = ReportConsistencyConfig(weight=weight, temperature=temperature, reduction=reduction)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        sample_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss = report_consistency_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            pad_mask=pad_mask,
            sample_mask=sample_mask,
            temperature=self.config.temperature,
            reduction=self.config.reduction,
        )
        return loss * self.config.weight

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class EMAConfig:
    alpha: float = 0.99

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"EMA alpha must be in [0, 1], got {self.alpha}")


def copy_student_to_teacher(student: nn.Module, teacher: nn.Module) -> None:
    student_state = student.state_dict()
    teacher.load_state_dict(student_state)
    for param in teacher.parameters():
        param.requires_grad_(False)
    teacher.eval()


@torch.no_grad()
def update_teacher_ema(student: nn.Module, teacher: nn.Module, alpha: float) -> None:
    """Update teacher weights with theta_t = alpha * theta_t + (1-alpha) * theta_s."""
    EMAConfig(alpha=alpha)
    student_state = student.state_dict()
    teacher_state = teacher.state_dict()
    if student_state.keys() != teacher_state.keys():
        missing = sorted(set(student_state) ^ set(teacher_state))
        raise ValueError(f"Student/teacher state_dict keys do not match: {missing[:5]}")

    for key, teacher_value in teacher_state.items():
        student_value = student_state[key].detach().to(device=teacher_value.device)
        if torch.is_floating_point(teacher_value):
            teacher_value.mul_(alpha).add_(student_value, alpha=1.0 - alpha)
        else:
            teacher_value.copy_(student_value)

    for param in teacher.parameters():
        param.requires_grad_(False)
    teacher.eval()


class EMATeacherUpdater:
    def __init__(self, alpha: float = 0.99) -> None:
        self.config = EMAConfig(alpha=alpha)

    @property
    def alpha(self) -> float:
        return self.config.alpha

    def initialize(self, student: nn.Module, teacher: nn.Module) -> None:
        copy_student_to_teacher(student, teacher)

    def step(self, student: nn.Module, teacher: nn.Module) -> None:
        update_teacher_ema(student=student, teacher=teacher, alpha=self.alpha)

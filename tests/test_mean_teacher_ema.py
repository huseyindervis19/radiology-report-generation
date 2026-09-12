import pytest
import torch
from torch import nn

from src.models.ramt.ema import EMAConfig, EMATeacherUpdater, copy_student_to_teacher, update_teacher_ema
from src.models.ramt.student import RAMTStudent
from src.models.ramt.teacher import RAMTTeacher, create_teacher_from_student


class TinyReportModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(3, 4)
        self.decoder = nn.Linear(4, 5)
        self.register_buffer("step", torch.tensor(0, dtype=torch.long))

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(images)
        logits = self.decoder(hidden)
        return logits.unsqueeze(1).expand(-1, input_ids.shape[1], -1)

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)

    def generate(self, images: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
        length = max_length or 4
        return torch.ones(images.shape[0], length, dtype=torch.long, device=images.device)


def first_weight(module: nn.Module) -> torch.Tensor:
    return next(module.parameters())


def test_teacher_starts_as_student_copy_and_is_frozen():
    torch.manual_seed(1)
    student = RAMTStudent(TinyReportModel())
    teacher = create_teacher_from_student(student)

    for student_param, teacher_param in zip(student.parameters(), teacher.parameters()):
        assert torch.allclose(student_param, teacher_param)
        assert teacher_param.requires_grad is False
    assert not hasattr(teacher, "optimizer")


def test_teacher_forward_runs_under_no_grad():
    teacher = RAMTTeacher(TinyReportModel())
    images = torch.randn(2, 3, requires_grad=True)
    input_ids = torch.ones(2, 6, dtype=torch.long)

    output = teacher(images=images, input_ids=input_ids)

    assert output.shape == (2, 6, 5)
    assert output.requires_grad is False
    assert all(param.requires_grad is False for param in teacher.parameters())


def test_copy_student_to_teacher_matches_weights_and_buffers():
    student = RAMTStudent(TinyReportModel())
    teacher = RAMTTeacher(TinyReportModel())
    with torch.no_grad():
        first_weight(student).fill_(3.0)
        student.model.step.fill_(7)

    copy_student_to_teacher(student, teacher)

    assert torch.allclose(first_weight(teacher), first_weight(student))
    assert teacher.model.step.item() == 7
    assert all(param.requires_grad is False for param in teacher.parameters())


def test_ema_update_moves_teacher_toward_changed_student():
    student = RAMTStudent(TinyReportModel())
    teacher = create_teacher_from_student(student)
    old_teacher_value = first_weight(teacher).detach().clone()
    with torch.no_grad():
        first_weight(student).add_(2.0)
    expected = 0.5 * old_teacher_value + 0.5 * first_weight(student).detach()

    update_teacher_ema(student=student, teacher=teacher, alpha=0.5)

    assert torch.allclose(first_weight(teacher), expected)
    assert all(param.requires_grad is False for param in teacher.parameters())


def test_ema_updater_validates_alpha_and_steps():
    with pytest.raises(ValueError, match="alpha"):
        EMAConfig(alpha=1.1)

    student = RAMTStudent(TinyReportModel())
    teacher = RAMTTeacher(TinyReportModel())
    updater = EMATeacherUpdater(alpha=0.9)
    updater.initialize(student, teacher)
    with torch.no_grad():
        first_weight(student).add_(1.0)
    updater.step(student, teacher)

    assert updater.alpha == 0.9
    assert all(param.requires_grad is False for param in teacher.parameters())

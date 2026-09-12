import pytest
import torch

from src.losses.report_consistency import ReportConsistencyConfig, ReportConsistencyLoss, report_consistency_loss


def test_report_consistency_identical_distribution_is_near_zero():
    logits = torch.randn(2, 4, 7)

    loss = report_consistency_loss(logits, logits.clone())

    assert loss.item() < 1e-7


def test_report_consistency_different_distribution_is_higher():
    teacher_logits = torch.zeros(1, 2, 4)
    teacher_logits[..., 0] = 8.0
    matching_student = teacher_logits.clone()
    different_student = torch.zeros(1, 2, 4)
    different_student[..., 3] = 8.0

    matching_loss = report_consistency_loss(matching_student, teacher_logits)
    different_loss = report_consistency_loss(different_student, teacher_logits)

    assert matching_loss.item() < 1e-6
    assert different_loss.item() > matching_loss.item() + 1.0


def test_report_consistency_masks_pad_and_samples():
    student_logits = torch.zeros(2, 3, 5)
    teacher_logits = torch.zeros(2, 3, 5)
    teacher_logits[:, :, 0] = 4.0
    student_logits[:, :, 1] = 4.0
    pad_mask = torch.tensor([[True, True, False], [True, True, True]])
    sample_mask = torch.tensor([True, False])

    loss_none = report_consistency_loss(
        student_logits,
        teacher_logits,
        pad_mask=pad_mask,
        sample_mask=sample_mask,
        reduction="none",
    )
    loss_mean = report_consistency_loss(
        student_logits,
        teacher_logits,
        pad_mask=pad_mask,
        sample_mask=sample_mask,
        reduction="mean",
    )

    assert loss_none.shape == (2, 3)
    assert torch.equal(loss_none[0, 2], torch.tensor(0.0))
    assert torch.all(loss_none[1] == 0)
    assert loss_mean.item() > 0.0


def test_report_consistency_backward_only_updates_student_logits():
    student_logits = torch.randn(2, 4, 6, requires_grad=True)
    teacher_logits = torch.randn(2, 4, 6, requires_grad=True)
    pad_mask = torch.ones(2, 4, dtype=torch.bool)

    loss = report_consistency_loss(student_logits, teacher_logits, pad_mask=pad_mask)
    loss.backward()

    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()
    assert teacher_logits.grad is None


def test_report_consistency_module_applies_weight_and_temperature():
    student_logits = torch.randn(2, 3, 5, requires_grad=True)
    teacher_logits = torch.randn(2, 3, 5)
    base = report_consistency_loss(student_logits, teacher_logits, temperature=2.0)
    module = ReportConsistencyLoss(weight=0.25, temperature=2.0)

    weighted = module(student_logits, teacher_logits)

    assert torch.allclose(weighted, base * 0.25)


def test_report_consistency_validates_inputs():
    with pytest.raises(ValueError, match="student_logits"):
        report_consistency_loss(torch.randn(2, 3), torch.randn(2, 3))
    with pytest.raises(ValueError, match="shape mismatch"):
        report_consistency_loss(torch.randn(2, 3, 4), torch.randn(2, 3, 5))
    with pytest.raises(ValueError, match="pad_mask"):
        report_consistency_loss(torch.randn(2, 3, 4), torch.randn(2, 3, 4), pad_mask=torch.ones(2, 2))
    with pytest.raises(ValueError, match="sample_mask"):
        report_consistency_loss(torch.randn(2, 3, 4), torch.randn(2, 3, 4), sample_mask=torch.ones(3))
    with pytest.raises(ValueError, match="temperature"):
        ReportConsistencyConfig(temperature=0.0)
    with pytest.raises(ValueError, match="reduction"):
        ReportConsistencyConfig(reduction="batchmean")

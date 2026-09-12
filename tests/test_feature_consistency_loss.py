import pytest
import torch

from src.losses.feature_consistency import (
    FeatureConsistencyConfig,
    FeatureConsistencyLoss,
    correlation_feature_consistency,
    feature_consistency,
    gram_correlation,
    mse_feature_consistency,
    normalize_feature_map,
)


def test_mse_feature_consistency_identical_is_near_zero():
    features = torch.randn(2, 4, 5, 6)

    loss = mse_feature_consistency(features, features.clone())

    assert loss.item() < 1e-7


def test_mse_feature_consistency_different_is_higher():
    student = torch.zeros(2, 4, 5, 6)
    teacher = torch.ones(2, 4, 5, 6)

    loss = mse_feature_consistency(student, teacher, normalize=False)

    assert loss.item() == pytest.approx(1.0)


def test_correlation_feature_consistency_identical_and_different():
    student = torch.randn(2, 4, 5, 6)
    teacher = student.clone()
    different_teacher = torch.flip(student, dims=[2])

    identical_loss = correlation_feature_consistency(student, teacher)
    different_loss = correlation_feature_consistency(student, different_teacher)

    assert identical_loss.item() < 1e-7
    assert different_loss.item() > identical_loss.item()


def test_feature_consistency_backward_only_updates_student_features():
    student = torch.randn(2, 4, 5, 6, requires_grad=True)
    teacher = torch.randn(2, 4, 5, 6, requires_grad=True)

    loss = feature_consistency(student, teacher, mode="mse")
    loss.backward()

    assert student.grad is not None
    assert torch.isfinite(student.grad).all()
    assert teacher.grad is None


def test_feature_consistency_module_weight_and_correlation_mode():
    student = torch.randn(2, 4, 5, 6, requires_grad=True)
    teacher = torch.randn(2, 4, 5, 6)
    base = feature_consistency(student, teacher, mode="correlation")
    module = FeatureConsistencyLoss(mode="correlation", weight=0.25)

    weighted = module(student, teacher)

    assert torch.allclose(weighted, base * 0.25)


def test_normalize_feature_map_and_gram_shapes():
    features = torch.randn(2, 4, 5, 6)

    normalized = normalize_feature_map(features)
    gram = gram_correlation(features)

    assert normalized.shape == features.shape
    assert gram.shape == (2, 4, 4)
    assert torch.allclose(gram, gram.transpose(1, 2), atol=1e-6)


def test_feature_consistency_validates_inputs_and_config():
    with pytest.raises(ValueError, match="student_features"):
        feature_consistency(torch.randn(2, 3), torch.randn(2, 3))
    with pytest.raises(ValueError, match="shape mismatch"):
        feature_consistency(torch.randn(2, 3, 4, 5), torch.randn(2, 3, 4, 6))
    with pytest.raises(ValueError, match="Unsupported"):
        FeatureConsistencyConfig(mode="unknown")
    with pytest.raises(ValueError, match="weight"):
        FeatureConsistencyConfig(weight=-1.0)
    with pytest.raises(ValueError, match="eps"):
        FeatureConsistencyConfig(eps=0.0)

import pytest
import torch

from src.models.visual_encoder import DenseNet121VisualEncoder, create_visual_encoder


def test_densenet121_visual_encoder_preserves_spatial_features():
    encoder = create_visual_encoder(pretrained=False, freeze_encoder=False)
    encoder.eval()
    images = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        features = encoder(images)

    assert features.ndim == 4
    assert features.shape[0] == 2
    assert features.shape[1] == 1024
    assert features.shape[2] > 1
    assert features.shape[3] > 1


def test_densenet121_visual_encoder_freeze_flag_disables_gradients():
    encoder = DenseNet121VisualEncoder(pretrained=False, freeze_encoder=True)

    assert encoder.freeze_encoder is True
    assert all(not parameter.requires_grad for parameter in encoder.features.parameters())

    encoder.unfreeze()

    assert encoder.freeze_encoder is False
    assert all(parameter.requires_grad for parameter in encoder.features.parameters())


def test_densenet121_visual_encoder_validates_input_shape():
    encoder = create_visual_encoder(pretrained=False)

    with pytest.raises(ValueError, match="Expected images"):
        encoder(torch.randn(3, 224, 224))

    with pytest.raises(ValueError, match="Expected 3 image channels"):
        encoder(torch.randn(1, 1, 224, 224))

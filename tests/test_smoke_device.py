import torch

from src.utils.device import get_device


def test_get_device_auto_returns_supported_device():
    device = get_device("auto")
    assert device.type in {"cuda", "mps", "cpu"}


def test_tensor_moves_to_selected_device():
    device = get_device("auto")
    tensor = torch.randn(1, 2).to(device)
    assert tensor.device.type == device.type

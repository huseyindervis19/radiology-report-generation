from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.utils.device import describe_device, get_device, get_device_diagnostics
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def main() -> None:
    logger = get_logger("smoke_test_device")
    set_seed(42)

    device = get_device("auto")
    diagnostics = get_device_diagnostics()
    logger.info("Torch version: %s", torch.__version__)
    logger.info("Device diagnostics: %s", diagnostics)
    logger.info("Device detail: %s", describe_device(device))
    logger.info("Device: %s", device.type)

    tensor = torch.randn(2, 3)
    logger.info("Tensor shape before move: %s", tuple(tensor.shape))
    tensor = tensor.to(device)
    logger.info("Tensor shape after move: %s", tuple(tensor.shape))
    logger.info("Tensor device: %s", tensor.device.type)

    print(f"Device: {device.type}")
    print(f"Tensor device: {tensor.device.type}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / "checkpoints" / "torch_cache"))

import torch

from src.datasets.iu_xray import create_iu_xray_dataloader
from src.models.visual_encoder import create_visual_encoder
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger


def read_bool_from_config(config_path: Path, dotted_key: str, default: bool) -> bool:
    if not config_path.exists():
        return default
    parts = dotted_key.split(".")
    current_section: list[str] = []
    pattern = re.compile(r"^(\s*)([A-Za-z_]+):\s*(.*)$")
    values: dict[str, str] = {}
    for line in config_path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if not match:
            continue
        indent, key, value = match.groups()
        level = len(indent) // 2
        current_section = current_section[:level]
        if value:
            values[".".join([*current_section, key])] = value.strip()
        else:
            current_section.append(key)

    raw_value = values.get(dotted_key)
    if raw_value is None:
        return default
    if raw_value.lower() in {"true", "yes", "1"}:
        return True
    if raw_value.lower() in {"false", "no", "0"}:
        return False
    raise ValueError(f"Config value for {dotted_key} is not boolean: {raw_value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test DenseNet121 visual encoder on an IU X-Ray batch.")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/val.csv"))
    parser.add_argument("--vocab-json", type=Path, default=Path("data/processed/vocab.json"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=80)
    parser.add_argument("--pretrained", choices=["config", "true", "false"], default="config")
    parser.add_argument("--freeze-encoder", choices=["config", "true", "false"], default="config")
    return parser.parse_args()


def resolve_bool_arg(value: str, config_path: Path, dotted_key: str, default: bool) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    return read_bool_from_config(config_path, dotted_key, default)


def main() -> int:
    args = parse_args()
    logger = get_logger("smoke_test_visual_encoder")
    try:
        pretrained = resolve_bool_arg(args.pretrained, args.config, "model.pretrained", True)
        freeze_encoder = resolve_bool_arg(args.freeze_encoder, args.config, "model.freeze_encoder", True)
        tokenizer = WordTokenizer.load_json(args.vocab_json)
        dataloader = create_iu_xray_dataloader(
            split_csv=args.split_csv,
            tokenizer=tokenizer,
            image_size=args.image_size,
            split="val",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            project_root=PROJECT_ROOT,
            max_length=args.max_length,
            shuffle=False,
        )
        device = get_device("auto")
        encoder = create_visual_encoder(pretrained=pretrained, freeze_encoder=freeze_encoder).to(device)
        encoder.eval()

        batch = next(iter(dataloader))
        images = batch["image"].to(device)
        logger.info("Device diagnostics: %s", get_device_diagnostics())
        logger.info("Device: %s", device.type)
        logger.info("Pretrained: %s", pretrained)
        logger.info("Freeze encoder: %s", freeze_encoder)
        logger.info("Input image shape: %s", tuple(images.shape))
        with torch.no_grad():
            features = encoder(images)
        logger.info("Output feature shape: %s", tuple(features.shape))
        logger.info("Output feature device: %s", features.device.type)
        logger.info("Output feature dtype: %s", features.dtype)

        print(f"Device: {device.type}")
        print(f"Input: {tuple(images.shape)}")
        print(f"Output: {tuple(features.shape)}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

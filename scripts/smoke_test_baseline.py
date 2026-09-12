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
from src.models.baseline import create_baseline_model
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger


def read_config_values(config_path: Path) -> dict[str, str]:
    if not config_path.exists():
        return {}
    current_section: list[str] = []
    values: dict[str, str] = {}
    pattern = re.compile(r"^(\s*)([A-Za-z_]+):\s*(.*)$")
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
    return values


def config_bool(values: dict[str, str], key: str, default: bool) -> bool:
    raw = values.get(key)
    if raw is None:
        return default
    return raw.lower() in {"true", "yes", "1"}


def config_int(values: dict[str, str], key: str, default: int) -> int:
    raw = values.get(key)
    return int(raw) if raw is not None else default


def config_float(values: dict[str, str], key: str, default: float) -> float:
    raw = values.get(key)
    return float(raw) if raw is not None else default


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test baseline report generator forward and greedy decode.")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/val.csv"))
    parser.add_argument("--vocab-json", type=Path, default=Path("data/processed/vocab.json"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pretrained", choices=["config", "true", "false"], default="config")
    parser.add_argument("--generation-max-length", type=int, default=12)
    return parser.parse_args()


def resolve_pretrained(value: str, config_values: dict[str, str]) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    return config_bool(config_values, "model.pretrained", True)


def main() -> int:
    args = parse_args()
    logger = get_logger("smoke_test_baseline")
    try:
        config_values = read_config_values(args.config)
        max_length = config_int(config_values, "decoder.max_length", 80)
        tokenizer = WordTokenizer.load_json(args.vocab_json)
        dataloader = create_iu_xray_dataloader(
            split_csv=args.split_csv,
            tokenizer=tokenizer,
            image_size=args.image_size,
            split="val",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            project_root=PROJECT_ROOT,
            max_length=max_length,
            shuffle=False,
        )
        pretrained = resolve_pretrained(args.pretrained, config_values)
        model = create_baseline_model(
            vocab_size=tokenizer.vocab_size,
            pad_id=tokenizer.pad_id,
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            pretrained=pretrained,
            freeze_encoder=config_bool(config_values, "model.freeze_encoder", True),
            d_model=config_int(config_values, "decoder.d_model", 256),
            nhead=config_int(config_values, "decoder.nhead", 4),
            num_layers=config_int(config_values, "decoder.num_layers", 2),
            dim_feedforward=config_int(config_values, "decoder.dim_feedforward", 512),
            dropout=config_float(config_values, "decoder.dropout", 0.1),
            max_length=max_length,
        )

        device = get_device("auto")
        model = model.to(device)
        model.eval()
        batch = next(iter(dataloader))
        images = batch["image"].to(device)
        input_ids = batch["input_ids"].to(device)

        logger.info("Device diagnostics: %s", get_device_diagnostics())
        logger.info("Device: %s", device.type)
        logger.info("Input image shape: %s", tuple(images.shape))
        logger.info("Input token shape: %s", tuple(input_ids.shape))
        with torch.no_grad():
            logits = model(images=images, input_ids=input_ids)
            generated = model.generate(images=images, max_length=args.generation_max_length)
        logger.info("Forward logits shape: %s", tuple(logits.shape))
        logger.info("Generated ids shape: %s", tuple(generated.shape))
        logger.info("Generated ids: %s", generated[0].detach().cpu().tolist())
        logger.info("Generated text: %s", tokenizer.decode(generated[0].detach().cpu().tolist()))
        logger.info("Raw report: %s", batch["raw_report"][0][:240])

        print(f"Device: {device.type}")
        print(f"Forward: {tuple(logits.shape)}")
        print(f"Greedy generation ids: {generated[0].detach().cpu().tolist()}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

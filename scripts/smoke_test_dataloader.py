from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.iu_xray import create_iu_xray_dataloader
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test IU X-Ray Dataset/DataLoader.")
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/train.csv"))
    parser.add_argument("--vocab-json", type=Path, default=Path("data/processed/vocab.json"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=80)
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = get_logger("smoke_test_dataloader")
    try:
        tokenizer = WordTokenizer.load_json(args.vocab_json)
        dataloader = create_iu_xray_dataloader(
            split_csv=args.split_csv,
            tokenizer=tokenizer,
            image_size=args.image_size,
            split=args.split,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            project_root=PROJECT_ROOT,
            max_length=args.max_length,
            shuffle=False,
        )
        device = get_device("auto")
        batch = next(iter(dataloader))
        images = batch["image"].to(device)
        input_ids = batch["input_ids"].to(device)
        target_ids = batch["target_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        logger.info("Device diagnostics: %s", get_device_diagnostics())
        logger.info("Device: %s", device.type)
        logger.info("Batch image shape: %s", tuple(images.shape))
        logger.info("Batch input_ids shape: %s", tuple(input_ids.shape))
        logger.info("Batch target_ids shape: %s", tuple(target_ids.shape))
        logger.info("Batch attention_mask shape: %s", tuple(attention_mask.shape))
        logger.info("Image tensor device: %s", images.device.type)
        logger.info("input_ids device: %s", input_ids.device.type)
        logger.info("target_ids device: %s", target_ids.device.type)
        for index, report in enumerate(batch["raw_report"][:2], start=1):
            logger.info("Raw report %d | study_id=%s | image_id=%s | %s", index, batch["study_id"][index - 1], batch["image_id"][index - 1], report[:240])

        print(f"Device: {device.type}")
        print(f"Batch image shape: {tuple(images.shape)}")
        print(f"Batch input_ids: {tuple(input_ids.shape)}")
        print(f"Batch target_ids: {tuple(target_ids.shape)}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

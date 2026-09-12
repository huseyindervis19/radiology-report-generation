from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.datasets.ramt_semi_supervised import RAMTSemiSupervisedIUXRayDataset, create_ramt_dataloader
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import get_nested, load_yaml_config
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test RAMT semi-supervised batch + dual augmentation pipeline.")
    parser.add_argument("--config", type=Path, default=Path("configs/ramt_m2.yaml"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/train.csv"))
    parser.add_argument("--vocab-json", type=Path, default=Path("data/processed/vocab.json"))
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = get_logger("smoke_test_ramt_batch")
    try:
        ramt_config = load_yaml_config(args.config, schema="ramt")
        baseline_config = load_yaml_config(args.baseline_config, schema="baseline")
        seed = int(get_nested(ramt_config, "seed", 42))
        set_seed(seed)
        tokenizer = WordTokenizer.load_json(args.vocab_json)
        image_size = int(get_nested(baseline_config, "image.size", 224))
        max_length = int(get_nested(baseline_config, "decoder.max_length", 80))
        labeled_fraction = float(get_nested(ramt_config, "ramt.labeled_fraction", 0.25))
        labeled_per_batch = int(get_nested(ramt_config, "ramt.labeled_per_batch", 1))
        unlabeled_per_batch = int(get_nested(ramt_config, "ramt.unlabeled_per_batch", 3))
        batch_size = args.batch_size or int(get_nested(ramt_config, "ramt.physical_batch_size", 4))
        dataset = RAMTSemiSupervisedIUXRayDataset(
            split_csv=args.split_csv,
            tokenizer=tokenizer,
            image_size=image_size,
            project_root=PROJECT_ROOT,
            max_length=max_length,
            labeled_fraction=labeled_fraction,
            seed=seed,
            split="train",
        )
        dataloader = create_ramt_dataloader(
            split_csv=args.split_csv,
            tokenizer=tokenizer,
            image_size=image_size,
            batch_size=batch_size,
            labeled_fraction=labeled_fraction,
            labeled_per_batch=labeled_per_batch,
            unlabeled_per_batch=unlabeled_per_batch,
            seed=seed,
            num_workers=args.num_workers,
            project_root=PROJECT_ROOT,
            max_length=max_length,
            split="train",
        )
        batch = next(iter(dataloader))
        device = get_device(str(get_nested(ramt_config, "device", get_nested(baseline_config, "device", "auto"))))
        student_images = batch["student_image"].to(device)
        teacher_images = batch["teacher_image"].to(device)
        labeled_mask = batch["labeled_mask"].to(device)
        view_l1_diff = torch.mean(torch.abs(student_images - teacher_images)).detach().cpu().item()

        logger.info("Device diagnostics: %s", get_device_diagnostics())
        logger.info("Device: %s", device.type)
        logger.info("Dataset size: %d", len(dataset))
        logger.info("Labeled count: %d", len(dataset.semi_split.labeled_indices))
        logger.info("Unlabeled count: %d", len(dataset.semi_split.unlabeled_indices))
        logger.info("Student image shape: %s", tuple(student_images.shape))
        logger.info("Teacher image shape: %s", tuple(teacher_images.shape))
        logger.info("Input ids shape: %s", tuple(batch["input_ids"].shape))
        logger.info("Target ids shape: %s", tuple(batch["target_ids"].shape))
        logger.info("Labeled mask: %s", labeled_mask.detach().cpu().tolist())
        logger.info("Student/teacher mean absolute view diff: %.6f", view_l1_diff)
        print(f"Device: {device.type}")
        print(f"Dataset size: {len(dataset)}")
        print(f"Labeled count: {len(dataset.semi_split.labeled_indices)}")
        print(f"Unlabeled count: {len(dataset.semi_split.unlabeled_indices)}")
        print(f"Student image shape: {tuple(student_images.shape)}")
        print(f"Teacher image shape: {tuple(teacher_images.shape)}")
        print(f"Input ids shape: {tuple(batch['input_ids'].shape)}")
        print(f"Target ids shape: {tuple(batch['target_ids'].shape)}")
        print(f"Labeled mask: {labeled_mask.detach().cpu().tolist()}")
        print(f"Batch labeled count: {int(labeled_mask.sum().item())}")
        print(f"Batch unlabeled count: {int((~labeled_mask).sum().item())}")
        print(f"Student/teacher mean absolute view diff: {view_l1_diff:.6f}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

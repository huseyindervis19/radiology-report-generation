import csv
from pathlib import Path

import torch
from PIL import Image

from src.datasets.iu_xray import IUXRayDataset, create_iu_xray_dataloader, iu_xray_collate_fn
from src.preprocessing.tokenizer import WordTokenizer


def make_image(path: Path, value: int) -> None:
    image = Image.new("L", (32, 24), color=value)
    image.save(path)


def write_split_csv(path: Path) -> None:
    rows = [
        {
            "study_id": "S1",
            "image_id": "I1",
            "image_path": "images/I1.png",
            "target_report": "No pneumothorax. Normal heart.",
            "processed_target_report": "no pneumothorax. normal heart.",
        },
        {
            "study_id": "S2",
            "image_id": "I2",
            "image_path": "images/I2.png",
            "target_report": "Mild opacity.",
            "processed_target_report": "mild opacity.",
        },
    ]
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_iu_xray_dataset_loads_image_and_tokens(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    make_image(images_dir / "I1.png", 120)
    make_image(images_dir / "I2.png", 160)
    split_csv = tmp_path / "train.csv"
    write_split_csv(split_csv)
    tokenizer = WordTokenizer.build(["no pneumothorax. normal heart.", "mild opacity."], max_length=10)

    dataset = IUXRayDataset(
        split_csv=split_csv,
        tokenizer=tokenizer,
        image_size=64,
        split="val",
        project_root=tmp_path,
        max_length=10,
    )
    item = dataset[0]

    assert item["image"].shape == (3, 64, 64)
    assert item["image"].dtype == torch.float32
    assert item["input_ids"].ndim == 1
    assert item["target_ids"].ndim == 1
    assert item["input_ids"][0].item() == tokenizer.bos_id
    assert item["target_ids"][-1].item() == tokenizer.eos_id
    assert item["attention_mask"].sum().item() == item["input_ids"].numel()
    assert item["raw_report"].startswith("No pneumothorax")
    assert item["study_id"] == "S1"
    assert item["image_id"] == "I1"


def test_iu_xray_collate_pads_sequences(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    make_image(images_dir / "I1.png", 120)
    make_image(images_dir / "I2.png", 160)
    split_csv = tmp_path / "train.csv"
    write_split_csv(split_csv)
    tokenizer = WordTokenizer.build(["no pneumothorax. normal heart.", "mild opacity."], max_length=10)
    dataset = IUXRayDataset(split_csv, tokenizer, image_size=64, split="val", project_root=tmp_path, max_length=10)

    batch = iu_xray_collate_fn([dataset[0], dataset[1]], pad_id=tokenizer.pad_id)

    assert batch["image"].shape == (2, 3, 64, 64)
    assert batch["input_ids"].shape == batch["target_ids"].shape == batch["attention_mask"].shape
    assert batch["input_ids"].shape[0] == 2
    assert (batch["attention_mask"] == 0).any()
    assert len(batch["raw_report"]) == 2


def test_create_iu_xray_dataloader_returns_batch(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    make_image(images_dir / "I1.png", 120)
    make_image(images_dir / "I2.png", 160)
    split_csv = tmp_path / "train.csv"
    write_split_csv(split_csv)
    tokenizer = WordTokenizer.build(["no pneumothorax. normal heart.", "mild opacity."], max_length=10)

    dataloader = create_iu_xray_dataloader(
        split_csv=split_csv,
        tokenizer=tokenizer,
        image_size=64,
        split="val",
        batch_size=2,
        num_workers=0,
        project_root=tmp_path,
        max_length=10,
    )
    batch = next(iter(dataloader))

    assert batch["image"].shape == (2, 3, 64, 64)
    assert batch["input_ids"].shape[0] == 2
    assert batch["target_ids"].shape[0] == 2

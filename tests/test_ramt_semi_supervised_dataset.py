import csv
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw

from src.datasets.ramt_semi_supervised import (
    LabeledUnlabeledBatchSampler,
    RAMTSemiSupervisedIUXRayDataset,
    create_labeled_unlabeled_split,
    create_ramt_dataloader,
    ramt_dual_augment,
)
from src.preprocessing.tokenizer import WordTokenizer


def make_image(path: Path, value: int) -> None:
    image = Image.new("RGB", (40, 32), color=(value, value // 2, 255 - value))
    draw = ImageDraw.Draw(image)
    draw.rectangle((5, 3, 18, 20), fill=(255 - value, value, 40))
    image.save(path)


def write_split_csv(path: Path, count: int = 8) -> None:
    rows = []
    for index in range(count):
        rows.append(
            {
                "study_id": f"S{index}",
                "image_id": f"I{index}",
                "image_path": f"images/I{index}.png",
                "target_report": "No pneumothorax. Normal heart.",
                "processed_target_report": "no pneumothorax. normal heart.",
            }
        )
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_fixture(tmp_path: Path, count: int = 8) -> tuple[Path, WordTokenizer]:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for index in range(count):
        make_image(images_dir / f"I{index}.png", 40 + index * 20)
    split_csv = tmp_path / "train.csv"
    write_split_csv(split_csv, count=count)
    tokenizer = WordTokenizer.build(["no pneumothorax. normal heart."], max_length=10)
    return split_csv, tokenizer


def test_labeled_unlabeled_split_is_reproducible_and_roughly_25_percent():
    first = create_labeled_unlabeled_split(dataset_size=8, labeled_fraction=0.25, seed=123)
    second = create_labeled_unlabeled_split(dataset_size=8, labeled_fraction=0.25, seed=123)

    assert first == second
    assert len(first.labeled_indices) == 2
    assert len(first.unlabeled_indices) == 6
    assert set(first.labeled_indices).isdisjoint(first.unlabeled_indices)


def test_batch_sampler_yields_one_labeled_and_three_unlabeled():
    sampler = LabeledUnlabeledBatchSampler(
        labeled_indices=[0, 1],
        unlabeled_indices=[2, 3, 4, 5, 6, 7],
        labeled_per_batch=1,
        unlabeled_per_batch=3,
        seed=42,
    )
    batches = list(sampler)

    assert len(batches) == 2
    for batch in batches:
        assert len(batch) == 4
        assert sum(index in {0, 1} for index in batch) == 1
        assert sum(index in {2, 3, 4, 5, 6, 7} for index in batch) == 3


def test_ramt_dataset_returns_dual_views_and_labeled_mask(tmp_path: Path):
    split_csv, tokenizer = make_fixture(tmp_path)
    dataset = RAMTSemiSupervisedIUXRayDataset(
        split_csv=split_csv,
        tokenizer=tokenizer,
        image_size=32,
        project_root=tmp_path,
        max_length=10,
        labeled_fraction=0.25,
        seed=42,
        split="train",
    )
    item = dataset[0]

    assert item["student_image"].shape == (3, 32, 32)
    assert item["teacher_image"].shape == (3, 32, 32)
    assert item["input_ids"][0].item() == tokenizer.bos_id
    assert item["target_ids"][-1].item() == tokenizer.eos_id
    assert item["labeled_mask"].dtype == torch.bool
    assert len(dataset.semi_split.labeled_indices) == 2
    assert len(dataset.semi_split.unlabeled_indices) == 6


def test_dual_augmentation_is_reproducible_but_student_teacher_differ(tmp_path: Path):
    image_path = tmp_path / "image.png"
    make_image(image_path, 120)
    image = Image.open(image_path).convert("RGB")

    student_first = ramt_dual_augment(image, image_size=32, seed=99, view="student")
    student_second = ramt_dual_augment(image, image_size=32, seed=99, view="student")
    teacher = ramt_dual_augment(image, image_size=32, seed=99, view="teacher")

    assert torch.allclose(student_first, student_second)
    assert not torch.allclose(student_first, teacher)


def test_create_ramt_dataloader_batch_contains_labeled_mask_and_dual_views(tmp_path: Path):
    split_csv, tokenizer = make_fixture(tmp_path)
    dataloader = create_ramt_dataloader(
        split_csv=split_csv,
        tokenizer=tokenizer,
        image_size=32,
        batch_size=4,
        labeled_fraction=0.25,
        labeled_per_batch=1,
        unlabeled_per_batch=3,
        seed=42,
        num_workers=0,
        project_root=tmp_path,
        max_length=10,
        split="train",
    )
    batch = next(iter(dataloader))

    assert batch["student_image"].shape == (4, 3, 32, 32)
    assert batch["teacher_image"].shape == (4, 3, 32, 32)
    assert batch["input_ids"].shape[0] == 4
    assert batch["labeled_mask"].sum().item() == 1
    assert (~batch["labeled_mask"]).sum().item() == 3


def test_create_ramt_dataloader_validates_batch_ratio(tmp_path: Path):
    split_csv, tokenizer = make_fixture(tmp_path)

    with pytest.raises(ValueError, match="batch_size"):
        create_ramt_dataloader(
            split_csv=split_csv,
            tokenizer=tokenizer,
            image_size=32,
            batch_size=2,
            labeled_per_batch=1,
            unlabeled_per_batch=3,
            project_root=tmp_path,
        )


def test_eval_split_uses_deterministic_matching_views(tmp_path: Path):
    split_csv, tokenizer = make_fixture(tmp_path)
    dataset = RAMTSemiSupervisedIUXRayDataset(
        split_csv=split_csv,
        tokenizer=tokenizer,
        image_size=32,
        project_root=tmp_path,
        max_length=10,
        labeled_fraction=0.25,
        seed=42,
        split="val",
    )
    item = dataset[0]

    assert torch.allclose(item["student_image"], item["teacher_image"])
    assert item["labeled_mask"].item() is True

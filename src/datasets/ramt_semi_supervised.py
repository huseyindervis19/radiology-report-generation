from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
from PIL import Image
from torch.utils.data import BatchSampler, DataLoader, Dataset
from torchvision.transforms import InterpolationMode, functional as TF

from src.datasets.iu_xray import pad_1d_tensors
from src.preprocessing.image import IMAGENET_MEAN, IMAGENET_STD, build_image_transform
from src.preprocessing.tokenizer import WordTokenizer


@dataclass(frozen=True)
class SemiSupervisedSplit:
    labeled_indices: list[int]
    unlabeled_indices: list[int]


def create_labeled_unlabeled_split(dataset_size: int, labeled_fraction: float = 0.25, seed: int = 42) -> SemiSupervisedSplit:
    if dataset_size <= 0:
        raise ValueError(f"dataset_size must be positive, got {dataset_size}")
    if not 0.0 < labeled_fraction < 1.0:
        raise ValueError(f"labeled_fraction must be in (0, 1), got {labeled_fraction}")
    indices = list(range(dataset_size))
    rng = random.Random(seed)
    rng.shuffle(indices)
    labeled_count = max(1, min(dataset_size - 1, round(dataset_size * labeled_fraction)))
    labeled_indices = sorted(indices[:labeled_count])
    unlabeled_indices = sorted(indices[labeled_count:])
    return SemiSupervisedSplit(labeled_indices=labeled_indices, unlabeled_indices=unlabeled_indices)


def ramt_dual_augment(image: Image.Image, image_size: int, seed: int, view: str) -> torch.Tensor:
    """M2-friendly deterministic stochastic transform for student/teacher views."""
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}")
    if view not in {"student", "teacher"}:
        raise ValueError(f"view must be 'student' or 'teacher', got {view}")
    rng = random.Random(seed + (17 if view == "student" else 31))
    image = TF.resize(image, [image_size, image_size], interpolation=InterpolationMode.BILINEAR)
    degrees = 5.0 if view == "student" else 3.0
    translate = int(round(image_size * (0.03 if view == "student" else 0.02)))
    angle = rng.uniform(-degrees, degrees)
    translations = (rng.randint(-translate, translate), rng.randint(-translate, translate))
    if rng.random() < 0.5:
        image = TF.hflip(image)
    image = TF.affine(
        image,
        angle=angle,
        translate=translations,
        scale=1.0,
        shear=[0.0, 0.0],
        interpolation=InterpolationMode.BILINEAR,
        fill=0,
    )
    tensor = TF.to_tensor(image)
    return TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)


class RAMTSemiSupervisedIUXRayDataset(Dataset):
    """IU X-Ray dataset that returns student/teacher augmented views and labeled mask."""

    def __init__(
        self,
        split_csv: Path | str,
        tokenizer: WordTokenizer,
        image_size: int = 224,
        project_root: Path | str | None = None,
        max_length: int | None = None,
        labeled_fraction: float = 0.25,
        seed: int = 42,
        split: str = "train",
    ) -> None:
        self.split_csv = Path(split_csv)
        self.tokenizer = tokenizer
        self.image_size = image_size
        self.project_root = Path(project_root) if project_root is not None else Path.cwd()
        self.max_length = max_length if max_length is not None else tokenizer.max_length
        self.seed = seed
        self.split = split
        self.rows = self._read_rows(self.split_csv)
        if not self.rows:
            raise ValueError(f"No rows found in split CSV: {self.split_csv}")
        if split == "train":
            self.semi_split = create_labeled_unlabeled_split(len(self.rows), labeled_fraction=labeled_fraction, seed=seed)
        else:
            all_indices = list(range(len(self.rows)))
            self.semi_split = SemiSupervisedSplit(labeled_indices=all_indices, unlabeled_indices=[])
        self.labeled_index_set = set(self.semi_split.labeled_indices)
        self.eval_transform = build_image_transform(image_size=image_size, split="val")

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def _read_rows(split_csv: Path) -> list[dict[str, str]]:
        with split_csv.open(newline="", encoding="utf-8") as csv_file:
            rows = list(csv.DictReader(csv_file))
        return [row for row in rows if row.get("image_path")]

    def _resolve_path(self, image_path: str) -> Path:
        path = Path(image_path)
        if path.is_absolute():
            return path
        return self.project_root / path

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        image_path = self._resolve_path(row["image_path"])
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found for study {row.get('study_id')}: {image_path}")
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
            if self.split == "train":
                item_seed = self.seed + index * 1009
                student_image = ramt_dual_augment(image, self.image_size, item_seed, "student")
                teacher_image = ramt_dual_augment(image, self.image_size, item_seed, "teacher")
            else:
                student_image = self.eval_transform(image)
                teacher_image = self.eval_transform(image)

        raw_report = row.get("target_report", "")
        processed_report = row.get("processed_target_report") or raw_report.lower()
        token_ids = self.tokenizer.encode(processed_report, add_special_tokens=True, max_length=self.max_length)
        if len(token_ids) < 2:
            raise ValueError(f"Encoded report is too short for study {row.get('study_id')}")
        input_ids = torch.tensor(token_ids[:-1], dtype=torch.long)
        target_ids = torch.tensor(token_ids[1:], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        is_labeled = index in self.labeled_index_set
        return {
            "student_image": student_image,
            "teacher_image": teacher_image,
            "input_ids": input_ids,
            "target_ids": target_ids,
            "attention_mask": attention_mask,
            "labeled_mask": torch.tensor(is_labeled, dtype=torch.bool),
            "is_labeled": is_labeled,
            "raw_report": raw_report,
            "processed_report": processed_report,
            "study_id": row["study_id"],
            "image_id": row["image_id"],
            "image_path": str(image_path),
            "dataset_index": index,
        }


class LabeledUnlabeledBatchSampler(BatchSampler):
    """Yield batches with a fixed labeled/unlabeled ratio for RAMT MVP training."""

    def __init__(
        self,
        labeled_indices: list[int],
        unlabeled_indices: list[int],
        labeled_per_batch: int = 1,
        unlabeled_per_batch: int = 3,
        seed: int = 42,
        drop_last: bool = True,
    ) -> None:
        if labeled_per_batch <= 0:
            raise ValueError(f"labeled_per_batch must be positive, got {labeled_per_batch}")
        if unlabeled_per_batch <= 0:
            raise ValueError(f"unlabeled_per_batch must be positive, got {unlabeled_per_batch}")
        if not labeled_indices:
            raise ValueError("At least one labeled index is required.")
        if not unlabeled_indices:
            raise ValueError("At least one unlabeled index is required.")
        self.labeled_indices = list(labeled_indices)
        self.unlabeled_indices = list(unlabeled_indices)
        self.labeled_per_batch = labeled_per_batch
        self.unlabeled_per_batch = unlabeled_per_batch
        self.seed = seed
        self.drop_last = drop_last

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed)
        labeled = self.labeled_indices.copy()
        unlabeled = self.unlabeled_indices.copy()
        rng.shuffle(labeled)
        rng.shuffle(unlabeled)
        labeled_cursor = 0
        unlabeled_cursor = 0
        max_batches = min(len(labeled) // self.labeled_per_batch, len(unlabeled) // self.unlabeled_per_batch)
        if not self.drop_last:
            max_batches = max(len(labeled), len(unlabeled))
        for _ in range(max_batches):
            if labeled_cursor + self.labeled_per_batch > len(labeled):
                if self.drop_last:
                    break
                rng.shuffle(labeled)
                labeled_cursor = 0
            if unlabeled_cursor + self.unlabeled_per_batch > len(unlabeled):
                if self.drop_last:
                    break
                rng.shuffle(unlabeled)
                unlabeled_cursor = 0
            batch = labeled[labeled_cursor : labeled_cursor + self.labeled_per_batch]
            batch += unlabeled[unlabeled_cursor : unlabeled_cursor + self.unlabeled_per_batch]
            labeled_cursor += self.labeled_per_batch
            unlabeled_cursor += self.unlabeled_per_batch
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        if self.drop_last:
            return min(len(self.labeled_indices) // self.labeled_per_batch, len(self.unlabeled_indices) // self.unlabeled_per_batch)
        return max(len(self.labeled_indices), len(self.unlabeled_indices))


def ramt_collate_fn(batch: list[dict[str, Any]], pad_id: int = 0) -> dict[str, Any]:
    return {
        "student_image": torch.stack([item["student_image"] for item in batch], dim=0),
        "teacher_image": torch.stack([item["teacher_image"] for item in batch], dim=0),
        "input_ids": pad_1d_tensors([item["input_ids"] for item in batch], pad_id),
        "target_ids": pad_1d_tensors([item["target_ids"] for item in batch], pad_id),
        "attention_mask": pad_1d_tensors([item["attention_mask"] for item in batch], 0),
        "labeled_mask": torch.stack([item["labeled_mask"] for item in batch], dim=0),
        "raw_report": [item["raw_report"] for item in batch],
        "processed_report": [item["processed_report"] for item in batch],
        "study_id": [item["study_id"] for item in batch],
        "image_id": [item["image_id"] for item in batch],
        "image_path": [item["image_path"] for item in batch],
        "dataset_index": torch.tensor([item["dataset_index"] for item in batch], dtype=torch.long),
    }


def create_ramt_dataloader(
    split_csv: Path | str,
    tokenizer: WordTokenizer,
    image_size: int = 224,
    batch_size: int = 4,
    labeled_fraction: float = 0.25,
    labeled_per_batch: int = 1,
    unlabeled_per_batch: int = 3,
    seed: int = 42,
    num_workers: int = 0,
    project_root: Path | str | None = None,
    max_length: int | None = None,
    split: str = "train",
) -> DataLoader:
    if split == "train" and batch_size != labeled_per_batch + unlabeled_per_batch:
        raise ValueError(
            "For train split, batch_size must equal labeled_per_batch + unlabeled_per_batch "
            f"({labeled_per_batch + unlabeled_per_batch}), got {batch_size}"
        )
    dataset = RAMTSemiSupervisedIUXRayDataset(
        split_csv=split_csv,
        tokenizer=tokenizer,
        image_size=image_size,
        project_root=project_root,
        max_length=max_length,
        labeled_fraction=labeled_fraction,
        seed=seed,
        split=split,
    )
    if split == "train":
        batch_sampler = LabeledUnlabeledBatchSampler(
            labeled_indices=dataset.semi_split.labeled_indices,
            unlabeled_indices=dataset.semi_split.unlabeled_indices,
            labeled_per_batch=labeled_per_batch,
            unlabeled_per_batch=unlabeled_per_batch,
            seed=seed,
            drop_last=True,
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            collate_fn=lambda batch: ramt_collate_fn(batch, tokenizer.pad_id),
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda batch: ramt_collate_fn(batch, tokenizer.pad_id),
    )

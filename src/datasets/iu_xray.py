from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.preprocessing.image import build_image_transform
from src.preprocessing.tokenizer import WordTokenizer


class IUXRayDataset(Dataset):
    """IU X-Ray image/report dataset for the baseline report-generation pipeline."""

    def __init__(
        self,
        split_csv: Path | str,
        tokenizer: WordTokenizer,
        image_size: int = 224,
        split: str = "train",
        project_root: Path | str | None = None,
        max_length: int | None = None,
        transform: Any | None = None,
    ) -> None:
        self.split_csv = Path(split_csv)
        self.tokenizer = tokenizer
        self.image_size = image_size
        self.split = split
        self.project_root = Path(project_root) if project_root is not None else Path.cwd()
        self.max_length = max_length if max_length is not None else tokenizer.max_length
        self.transform = transform if transform is not None else build_image_transform(image_size=image_size, split=split)
        self.rows = self._read_rows(self.split_csv)
        if not self.rows:
            raise ValueError(f"No rows found in split CSV: {self.split_csv}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        image_path = self._resolve_path(row["image_path"])
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found for study {row.get('study_id')}: {image_path}")

        with Image.open(image_path) as image:
            image_tensor = self.transform(image.convert("RGB"))

        raw_report = row.get("target_report", "")
        processed_report = row.get("processed_target_report") or raw_report.lower()
        token_ids = self.tokenizer.encode(processed_report, add_special_tokens=True, max_length=self.max_length)
        if len(token_ids) < 2:
            raise ValueError(f"Encoded report is too short for study {row.get('study_id')}")

        input_ids = torch.tensor(token_ids[:-1], dtype=torch.long)
        target_ids = torch.tensor(token_ids[1:], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        return {
            "image": image_tensor,
            "input_ids": input_ids,
            "target_ids": target_ids,
            "attention_mask": attention_mask,
            "raw_report": raw_report,
            "processed_report": processed_report,
            "study_id": row["study_id"],
            "image_id": row["image_id"],
            "image_path": str(image_path),
        }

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


def pad_1d_tensors(tensors: list[torch.Tensor], pad_value: int) -> torch.Tensor:
    if not tensors:
        raise ValueError("Cannot pad an empty tensor list.")
    max_length = max(tensor.numel() for tensor in tensors)
    padded = torch.full((len(tensors), max_length), pad_value, dtype=tensors[0].dtype)
    for index, tensor in enumerate(tensors):
        padded[index, : tensor.numel()] = tensor
    return padded


def iu_xray_collate_fn(batch: list[dict[str, Any]], pad_id: int = 0) -> dict[str, Any]:
    images = torch.stack([item["image"] for item in batch], dim=0)
    input_ids = pad_1d_tensors([item["input_ids"] for item in batch], pad_id)
    target_ids = pad_1d_tensors([item["target_ids"] for item in batch], pad_id)
    attention_mask = pad_1d_tensors([item["attention_mask"] for item in batch], 0)

    return {
        "image": images,
        "input_ids": input_ids,
        "target_ids": target_ids,
        "attention_mask": attention_mask,
        "raw_report": [item["raw_report"] for item in batch],
        "processed_report": [item["processed_report"] for item in batch],
        "study_id": [item["study_id"] for item in batch],
        "image_id": [item["image_id"] for item in batch],
        "image_path": [item["image_path"] for item in batch],
    }


def create_iu_xray_dataloader(
    split_csv: Path | str,
    tokenizer: WordTokenizer,
    image_size: int = 224,
    split: str = "train",
    batch_size: int = 4,
    num_workers: int = 0,
    shuffle: bool | None = None,
    project_root: Path | str | None = None,
    max_length: int | None = None,
) -> DataLoader:
    dataset = IUXRayDataset(
        split_csv=split_csv,
        tokenizer=tokenizer,
        image_size=image_size,
        split=split,
        project_root=project_root,
        max_length=max_length,
    )
    effective_shuffle = split == "train" if shuffle is None else shuffle
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=effective_shuffle,
        num_workers=num_workers,
        collate_fn=lambda batch: iu_xray_collate_fn(batch, tokenizer.pad_id),
    )

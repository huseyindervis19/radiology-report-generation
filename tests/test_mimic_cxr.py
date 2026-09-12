from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import pytest
import yaml
from PIL import Image

from scripts.smoke_test_mimic_cxr import run_smoke
from src.datasets.mimic_cxr import (
    audit_official_split,
    create_mimic_cxr_dataloader,
    parse_mimic_report,
    prepare_mimic_cxr,
    read_official_split,
    write_prepared_splits,
)
from src.preprocessing.tokenizer import WordTokenizer


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_mimic_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    split_rows = [
        {"dicom_id": "train-lat", "study_id": "50000001", "subject_id": "10000001", "split": "train"},
        {"dicom_id": "train-pa", "study_id": "50000001", "subject_id": "10000001", "split": "train"},
        {"dicom_id": "val-ap", "study_id": "50000002", "subject_id": "11000002", "split": "validate"},
        {"dicom_id": "test-pa", "study_id": "50000003", "subject_id": "12000003", "split": "test"},
    ]
    metadata_rows = [
        {"dicom_id": "train-lat", "ViewPosition": "LATERAL", "Rows": "64", "Columns": "64"},
        {"dicom_id": "train-pa", "ViewPosition": "PA", "Rows": "64", "Columns": "64"},
        {"dicom_id": "val-ap", "ViewPosition": "AP", "Rows": "64", "Columns": "64"},
        {"dicom_id": "test-pa", "ViewPosition": "PA", "Rows": "64", "Columns": "64"},
    ]
    split_csv = tmp_path / "mimic-cxr-2.0.0-split.csv"
    metadata_csv = tmp_path / "mimic-cxr-2.0.0-metadata.csv"
    write_csv(split_csv, split_rows)
    write_csv(metadata_csv, metadata_rows)
    images_root = tmp_path / "jpg"
    reports_root = tmp_path / "reports"
    for row in split_rows:
        subject = row["subject_id"]
        study = row["study_id"]
        image_dir = images_root / "files" / f"p{subject[:2]}" / f"p{subject}" / f"s{study}"
        image_dir.mkdir(parents=True, exist_ok=True)
        Image.new("L", (64, 64), color=120).save(image_dir / f"{row['dicom_id']}.jpg")
        report_dir = reports_root / "files" / f"p{subject[:2]}" / f"p{subject}"
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / f"s{study}.txt").write_text(
            "INDICATION: chest pain\nFINDINGS: No focal opacity.\nIMPRESSION: No acute disease.\n",
            encoding="utf-8",
        )
    return metadata_csv, split_csv, images_root, reports_root


def prepare_fixture(tmp_path: Path) -> tuple[dict[str, list[dict[str, str]]], Path]:
    metadata_csv, split_csv, images_root, reports_root = make_mimic_fixture(tmp_path)
    rows, _ = prepare_mimic_cxr(metadata_csv, split_csv, images_root, reports_root)
    output_dir = tmp_path / "splits"
    write_prepared_splits(rows, output_dir)
    return rows, output_dir


def test_official_split_supports_physionet_gzip_csv(tmp_path: Path) -> None:
    path = tmp_path / "mimic-cxr-2.0.0-split.csv.gz"
    rows = [{"dicom_id": "d1", "study_id": "50000001", "subject_id": "10000001", "split": "train"}]
    with gzip.open(path, "wt", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert read_official_split(path) == rows


def test_report_parser_uses_findings_and_impression_but_not_indication() -> None:
    report = parse_mimic_report(
        "INDICATION: possible pneumonia\nFINDINGS:\nLungs are clear.\nIMPRESSION: No acute process."
    )
    assert report.findings == "Lungs are clear."
    assert report.impression == "No acute process."
    assert report.target_report == "Lungs are clear. No acute process."
    assert "pneumonia" not in report.target_report.lower()


def test_prepare_uses_official_split_and_prefers_frontal_image(tmp_path: Path) -> None:
    metadata_csv, split_csv, images_root, reports_root = make_mimic_fixture(tmp_path)
    rows, audit = prepare_mimic_cxr(metadata_csv, split_csv, images_root, reports_root)

    assert {split: len(values) for split, values in rows.items()} == {"train": 1, "val": 1, "test": 1}
    assert rows["train"][0]["image_id"] == "train-pa"
    assert rows["train"][0]["view_position"] == "PA"
    assert rows["train"][0]["image_count"] == "2"
    assert rows["val"][0]["official_split"] == "validate"
    assert audit.split_subject_counts == {"train": 1, "val": 1, "test": 1}


def test_leakage_audit_rejects_subject_across_official_splits(tmp_path: Path) -> None:
    _, split_csv, _, _ = make_mimic_fixture(tmp_path)
    rows = read_official_split(split_csv)
    rows[-1]["subject_id"] = rows[0]["subject_id"]

    with pytest.raises(ValueError, match="split leakage"):
        audit_official_split(rows)


def test_mimic_dataloader_preserves_pipeline_contract(tmp_path: Path) -> None:
    rows, output_dir = prepare_fixture(tmp_path)
    tokenizer = WordTokenizer.build(
        [row["processed_target_report"] for split_rows in rows.values() for row in split_rows],
        max_length=16,
    )
    loader = create_mimic_cxr_dataloader(
        output_dir / "test.csv",
        tokenizer,
        image_size=64,
        split="test",
        batch_size=1,
        num_workers=0,
        max_length=16,
    )
    batch = next(iter(loader))
    assert batch["image"].shape == (1, 3, 64, 64)
    assert batch["input_ids"].shape == batch["target_ids"].shape
    assert batch["subject_id"] == ["12000003"]
    assert batch["official_split"] == ["test"]


def test_small_subset_forward_generation_and_evaluation_smoke(tmp_path: Path) -> None:
    rows, output_dir = prepare_fixture(tmp_path)
    tokenizer = WordTokenizer.build(
        [row["processed_target_report"] for split_rows in rows.values() for row in split_rows],
        max_length=16,
    )
    vocab_json = tmp_path / "vocab.json"
    tokenizer.save_json(vocab_json)
    config = {
        "seed": 42,
        "device": "cpu",
        "image": {"size": 64},
        "data": {
            "raw_images_dir": "unused",
            "raw_reports_dir": "unused",
            "processed_reports_csv": "unused",
            "splits_dir": "unused",
            "vocab_json": "unused",
        },
        "model": {"encoder": "densenet121", "pretrained": False, "freeze_encoder": True},
        "decoder": {
            "d_model": 32,
            "nhead": 4,
            "num_layers": 1,
            "dim_feedforward": 64,
            "dropout": 0.0,
            "max_length": 16,
        },
        "training": {
            "batch_size": 1,
            "accumulation_steps": 1,
            "epochs": 1,
            "lr_decoder": 0.0001,
            "lr_encoder": 0.00001,
            "num_workers": 0,
            "grad_clip_norm": 1.0,
        },
    }
    config_path = tmp_path / "baseline.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output_json = tmp_path / "smoke.json"
    payload = run_smoke(
        argparse.Namespace(
            config=config_path,
            split_csv=output_dir / "test.csv",
            vocab_json=vocab_json,
            batch_size=1,
            max_batches=1,
            generation_max_length=8,
            pretrained=False,
            output_json=output_json,
        )
    )
    assert payload["device"] == "cpu"
    assert payload["num_examples"] == 1
    assert payload["forward_shape"][0] == 1
    assert payload["forward_shape"][1] > 0
    assert payload["forward_shape"][2] == tokenizer.vocab_size
    assert payload["generated_shape"] == [1, 8]
    assert set(payload["metrics"]) == {"bleu_1", "bleu_2", "bleu_3", "bleu_4", "meteor", "rouge_l"}
    assert output_json.exists()

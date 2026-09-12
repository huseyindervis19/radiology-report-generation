from __future__ import annotations

import csv
from pathlib import Path

from scripts.select_mimic_subset import build_subset_paths


def test_subset_paths_follow_official_split_and_physionet_layout(tmp_path: Path) -> None:
    rows = [
        {"dicom_id": "d-train-1", "study_id": "5001", "subject_id": "10000001", "split": "train"},
        {"dicom_id": "d-train-2", "study_id": "5001", "subject_id": "10000001", "split": "train"},
        {"dicom_id": "d-val", "study_id": "5002", "subject_id": "11000002", "split": "validate"},
        {"dicom_id": "d-test", "study_id": "5003", "subject_id": "12000003", "split": "test"},
    ]
    split_csv = tmp_path / "split.csv"
    with split_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    paths, counts = build_subset_paths(split_csv, studies_per_split=1)

    assert counts == {"train": 1, "val": 1, "test": 1}
    assert paths == [
        "files/p10/p10000001/s5001/d-train-1.jpg",
        "files/p10/p10000001/s5001/d-train-2.jpg",
        "files/p11/p11000002/s5002/d-val.jpg",
        "files/p12/p12000003/s5003/d-test.jpg",
    ]

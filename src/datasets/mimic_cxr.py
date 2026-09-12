from __future__ import annotations

import csv
import gzip
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, TextIO

from torch.utils.data import DataLoader

from src.datasets.iu_xray import IUXRayDataset, iu_xray_collate_fn
from src.preprocessing.report import normalize_whitespace, preprocess_report
from src.preprocessing.tokenizer import WordTokenizer


OFFICIAL_SPLITS = {"train": "train", "validate": "val", "test": "test"}
FRONTAL_VIEWS = {"AP", "PA"}
SECTION_NAMES = {
    "EXAMINATION",
    "INDICATION",
    "HISTORY",
    "TECHNIQUE",
    "COMPARISON",
    "FINDINGS",
    "IMPRESSION",
    "CONCLUSION",
}
PREPARED_FIELDS = [
    "subject_id",
    "study_id",
    "image_id",
    "image_path",
    "findings",
    "impression",
    "target_report",
    "processed_target_report",
    "official_split",
    "view_position",
    "all_image_ids",
    "image_count",
    "source_report",
]


@dataclass(frozen=True)
class MIMICReport:
    findings: str
    impression: str
    target_report: str
    sections: dict[str, str]


@dataclass(frozen=True)
class LeakageAudit:
    split_subject_counts: dict[str, int]
    split_study_counts: dict[str, int]


def _open_csv(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, mode="rt", newline="", encoding="utf-8")
    return path.open(newline="", encoding="utf-8")


def _require_columns(fieldnames: Iterable[str] | None, required: set[str], source: Path) -> None:
    available = set(fieldnames or [])
    missing = sorted(required - available)
    if missing:
        raise ValueError(f"{source} is missing required columns: {', '.join(missing)}")


def _normalize_section(value: str) -> str:
    return normalize_whitespace(value.replace("___", " "))


def parse_mimic_report(text: str) -> MIMICReport:
    """Parse MIMIC report sections without including indication in the target."""
    sections: dict[str, list[str]] = defaultdict(list)
    active: str | None = None
    preamble: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = re.match(r"^([A-Z][A-Z /_-]+?):\s*(.*)$", line)
        if match:
            candidate = match.group(1).strip().replace(" ", "_")
            if candidate in SECTION_NAMES:
                active = candidate
                if match.group(2):
                    sections[active].append(match.group(2))
                continue
        heading = line.rstrip(":").strip().replace(" ", "_")
        if heading in SECTION_NAMES:
            active = heading
            continue
        if active is None:
            if line.upper() != "FINAL REPORT":
                preamble.append(line)
        else:
            sections[active].append(line)

    normalized = {name: _normalize_section(" ".join(lines)) for name, lines in sections.items()}
    findings = normalized.get("FINDINGS", "")
    impression = normalized.get("IMPRESSION", "") or normalized.get("CONCLUSION", "")
    target_report = f"{findings} {impression}".strip() if findings and impression else findings or impression
    if not target_report:
        target_report = _normalize_section(" ".join(preamble))
    return MIMICReport(findings, impression, target_report, normalized)



def mimic_files_root(root: Path | str) -> Path:
    root_path = Path(root)
    return root_path if root_path.name == "files" else root_path / "files"


def mimic_image_path(root: Path | str, subject_id: str, study_id: str, dicom_id: str) -> Path:
    subject = str(subject_id)
    return mimic_files_root(root) / f"p{subject[:2]}" / f"p{subject}" / f"s{study_id}" / f"{dicom_id}.jpg"


def mimic_report_path(root: Path | str, subject_id: str, study_id: str) -> Path:
    subject = str(subject_id)
    return mimic_files_root(root) / f"p{subject[:2]}" / f"p{subject}" / f"s{study_id}.txt"


def read_official_split(path: Path | str) -> list[dict[str, str]]:
    split_path = Path(path)
    with _open_csv(split_path) as split_file:
        reader = csv.DictReader(split_file)
        required = {"dicom_id", "study_id", "subject_id", "split"}
        _require_columns(reader.fieldnames, required, split_path)
        rows = [{key: str(value).strip() for key, value in row.items()} for row in reader]
    invalid = sorted({row["split"] for row in rows} - set(OFFICIAL_SPLITS))
    if invalid:
        raise ValueError(f"Unsupported official MIMIC split values: {', '.join(invalid)}")
    if not rows:
        raise ValueError(f"No rows found in official split file: {split_path}")
    return rows


def audit_official_split(rows: list[dict[str, str]]) -> LeakageAudit:
    subject_splits: dict[str, set[str]] = defaultdict(set)
    study_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        normalized_split = OFFICIAL_SPLITS[row["split"]]
        subject_splits[row["subject_id"]].add(normalized_split)
        study_splits[row["study_id"]].add(normalized_split)
    subject_overlap = sorted(subject for subject, splits in subject_splits.items() if len(splits) > 1)
    study_overlap = sorted(study for study, splits in study_splits.items() if len(splits) > 1)
    if subject_overlap or study_overlap:
        raise ValueError(
            "MIMIC split leakage detected: "
            f"subjects={subject_overlap[:5]}, studies={study_overlap[:5]}"
        )
    return LeakageAudit(
        split_subject_counts={
            split: len({row["subject_id"] for row in rows if OFFICIAL_SPLITS[row["split"]] == split})
            for split in OFFICIAL_SPLITS.values()
        },
        split_study_counts={
            split: len({row["study_id"] for row in rows if OFFICIAL_SPLITS[row["split"]] == split})
            for split in OFFICIAL_SPLITS.values()
        },
    )



def read_selected_metadata(path: Path | str, selected_ids: set[str]) -> dict[str, dict[str, str]]:
    metadata_path = Path(path)
    selected: dict[str, dict[str, str]] = {}
    with _open_csv(metadata_path) as metadata_file:
        reader = csv.DictReader(metadata_file)
        _require_columns(reader.fieldnames, {"dicom_id", "ViewPosition"}, metadata_path)
        for row in reader:
            dicom_id = str(row["dicom_id"]).strip()
            if dicom_id in selected_ids:
                selected[dicom_id] = {key: str(value or "").strip() for key, value in row.items()}
    missing = sorted(selected_ids - set(selected))
    if missing:
        raise ValueError(f"Metadata is missing {len(missing)} selected dicom_id values: {missing[:5]}")
    return selected


def select_studies(
    rows: list[dict[str, str]], max_studies_per_split: int | None
) -> dict[str, list[list[dict[str, str]]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        split = OFFICIAL_SPLITS[row["split"]]
        grouped[(split, row["subject_id"], row["study_id"])].append(row)
    selected: dict[str, list[list[dict[str, str]]]] = {split: [] for split in OFFICIAL_SPLITS.values()}
    for key in sorted(grouped):
        split = key[0]
        if max_studies_per_split is None or len(selected[split]) < max_studies_per_split:
            selected[split].append(grouped[key])
    return selected


def _representative_image(
    study_rows: list[dict[str, str]], metadata: dict[str, dict[str, str]]
) -> dict[str, str]:
    def priority(row: dict[str, str]) -> tuple[int, str]:
        view = metadata[row["dicom_id"]].get("ViewPosition", "").upper()
        return (0 if view in FRONTAL_VIEWS else 1, row["dicom_id"])

    return min(study_rows, key=priority)


def _relative_or_absolute(path: Path, project_root: Path | None) -> str:
    if project_root is not None:
        try:
            return str(path.relative_to(project_root))
        except ValueError:
            pass
    return str(path)


def prepare_mimic_cxr(
    metadata_csv: Path | str,
    official_split_csv: Path | str,
    images_root: Path | str,
    reports_root: Path | str,
    max_studies_per_split: int | None = None,
    require_files: bool = True,
    project_root: Path | str | None = None,
) -> tuple[dict[str, list[dict[str, str]]], LeakageAudit]:
    if max_studies_per_split is not None and max_studies_per_split <= 0:
        raise ValueError("max_studies_per_split must be positive when provided.")
    split_rows = read_official_split(official_split_csv)
    audit = audit_official_split(split_rows)
    studies = select_studies(split_rows, max_studies_per_split)
    selected_ids = {
        row["dicom_id"]
        for split_studies in studies.values()
        for study_rows in split_studies
        for row in study_rows
    }
    metadata = read_selected_metadata(metadata_csv, selected_ids)
    root = Path(project_root) if project_root is not None else None
    prepared: dict[str, list[dict[str, str]]] = {split: [] for split in OFFICIAL_SPLITS.values()}
    for split, split_studies in studies.items():
        for study_rows in split_studies:
            selected = _representative_image(study_rows, metadata)
            subject_id = selected["subject_id"]
            study_id = selected["study_id"]
            image_path = mimic_image_path(images_root, subject_id, study_id, selected["dicom_id"])
            report_path = mimic_report_path(reports_root, subject_id, study_id)
            if not image_path.exists():
                if require_files:
                    raise FileNotFoundError(f"MIMIC image not found: {image_path}")
                continue
            if not report_path.exists():
                if require_files:
                    raise FileNotFoundError(f"MIMIC report not found: {report_path}")
                continue
            report = parse_mimic_report(report_path.read_text(encoding="utf-8"))
            if not report.target_report:
                continue
            all_ids = sorted(row["dicom_id"] for row in study_rows)
            prepared[split].append(
                {
                    "subject_id": subject_id,
                    "study_id": study_id,
                    "image_id": selected["dicom_id"],
                    "image_path": _relative_or_absolute(image_path, root),
                    "findings": report.findings,
                    "impression": report.impression,
                    "target_report": report.target_report,
                    "processed_target_report": preprocess_report(report.target_report),
                    "official_split": selected["split"],
                    "view_position": metadata[selected["dicom_id"]].get("ViewPosition", ""),
                    "all_image_ids": "|".join(all_ids),
                    "image_count": str(len(all_ids)),
                    "source_report": _relative_or_absolute(report_path, root),
                }
            )
    return prepared, audit



def write_prepared_splits(rows_by_split: dict[str, list[dict[str, str]]], output_dir: Path | str) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for split, rows in rows_by_split.items():
        path = destination / f"{split}.csv"
        with path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=PREPARED_FIELDS)
            writer.writeheader()
            writer.writerows(rows)


class MIMICCXRDataset(IUXRayDataset):
    """MIMIC-CXR dataset over normalized rows produced from the official split."""

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = super().__getitem__(index)
        row = self.rows[index]
        item.update(
            {
                "subject_id": row["subject_id"],
                "official_split": row.get("official_split", self.split),
                "view_position": row.get("view_position", ""),
            }
        )
        return item


def mimic_cxr_collate_fn(batch: list[dict[str, Any]], pad_id: int = 0) -> dict[str, Any]:
    result = iu_xray_collate_fn(batch, pad_id)
    result.update(
        {
            "subject_id": [item["subject_id"] for item in batch],
            "official_split": [item["official_split"] for item in batch],
            "view_position": [item["view_position"] for item in batch],
        }
    )
    return result


def create_mimic_cxr_dataloader(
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
    dataset = MIMICCXRDataset(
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
        collate_fn=lambda batch: mimic_cxr_collate_fn(batch, tokenizer.pad_id),
    )

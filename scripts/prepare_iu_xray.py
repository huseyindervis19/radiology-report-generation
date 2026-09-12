from __future__ import annotations

import argparse
import csv
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import get_logger


SECTION_LABELS = {"FINDINGS", "IMPRESSION", "INDICATION", "COMPARISON"}
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
CSV_FIELDS = [
    "study_id",
    "image_id",
    "image_path",
    "findings",
    "impression",
    "target_report",
    "indication",
    "comparison",
    "all_image_ids",
    "image_count",
    "selected_view",
    "missing_image_path",
    "source_xml",
]


@dataclass(frozen=True)
class ImageRef:
    image_id: str
    caption: str
    image_path: Path | None
    selected_view: str


@dataclass(frozen=True)
class ParsedReport:
    study_id: str
    images: list[ImageRef]
    findings: str
    impression: str
    indication: str
    comparison: str
    target_report: str
    source_xml: Path


def normalize_text(value: str | None) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", value).strip()


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def iter_elements_by_name(root: ET.Element, name: str) -> Iterable[ET.Element]:
    for element in root.iter():
        if local_name(element.tag) == name:
            yield element


def get_attr_case_insensitive(element: ET.Element, key: str) -> str | None:
    key_lower = key.lower()
    for attr_key, value in element.attrib.items():
        if attr_key.lower() == key_lower:
            return value
    return None


def extract_study_id(root: ET.Element, xml_path: Path) -> str:
    for tag_name in ("uId", "IUXRId", "pmcid"):
        for element in iter_elements_by_name(root, tag_name):
            value = get_attr_case_insensitive(element, "id") or normalize_text(element.text)
            if value:
                return value
    return xml_path.stem


def extract_sections(root: ET.Element) -> dict[str, str]:
    sections = {label: "" for label in SECTION_LABELS}
    for element in iter_elements_by_name(root, "AbstractText"):
        label = get_attr_case_insensitive(element, "Label")
        if not label:
            continue
        normalized_label = label.upper().strip()
        if normalized_label in sections:
            text = normalize_text(" ".join(element.itertext()))
            sections[normalized_label] = text
    return sections


def classify_view(caption: str) -> str:
    text = caption.lower()
    if any(term in text for term in ("frontal", "posteroanterior", "anteroposterior", " pa ", " ap ")):
        return "frontal"
    if "lateral" in text:
        return "lateral"
    return "unknown"


def resolve_image_path(images_dir: Path, image_id: str) -> Path | None:
    candidates = [images_dir / f"{image_id}{suffix}" for suffix in IMAGE_SUFFIXES]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    matches = []
    for suffix in IMAGE_SUFFIXES:
        matches.extend(images_dir.rglob(f"{image_id}{suffix}"))
    if matches:
        return sorted(matches)[0]
    return None


def extract_images(root: ET.Element, images_dir: Path) -> list[ImageRef]:
    images: list[ImageRef] = []
    for element in iter_elements_by_name(root, "parentImage"):
        image_id = get_attr_case_insensitive(element, "id")
        if not image_id:
            continue

        caption = ""
        for child in element:
            if local_name(child.tag) == "caption":
                caption = normalize_text(" ".join(child.itertext()))
                break

        selected_view = classify_view(f" {caption} ")
        images.append(
            ImageRef(
                image_id=image_id,
                caption=caption,
                image_path=resolve_image_path(images_dir, image_id),
                selected_view=selected_view,
            )
        )
    return images


def build_target_report(findings: str, impression: str) -> str:
    if findings and impression:
        return f"{findings} {impression}".strip()
    if findings:
        return findings
    return impression


def parse_report(xml_path: Path, images_dir: Path) -> ParsedReport:
    root = ET.parse(xml_path).getroot()
    sections = extract_sections(root)
    findings = sections["FINDINGS"]
    impression = sections["IMPRESSION"]
    target_report = build_target_report(findings, impression)
    return ParsedReport(
        study_id=extract_study_id(root, xml_path),
        images=extract_images(root, images_dir),
        findings=findings,
        impression=impression,
        indication=sections["INDICATION"],
        comparison=sections["COMPARISON"],
        target_report=target_report,
        source_xml=xml_path,
    )


def select_representative_image(images: list[ImageRef]) -> ImageRef | None:
    if not images:
        return None
    with_paths = [image for image in images if image.image_path is not None]
    frontal = [image for image in with_paths if image.selected_view == "frontal"]
    if frontal:
        return frontal[0]
    if with_paths:
        return with_paths[0]
    frontal_without_path = [image for image in images if image.selected_view == "frontal"]
    if frontal_without_path:
        return frontal_without_path[0]
    return images[0]


def report_to_row(report: ParsedReport) -> dict[str, str]:
    selected = select_representative_image(report.images)
    image_path = selected.image_path if selected and selected.image_path else None
    return {
        "study_id": report.study_id,
        "image_id": selected.image_id if selected else "",
        "image_path": str(image_path) if image_path else "",
        "findings": report.findings,
        "impression": report.impression,
        "target_report": report.target_report,
        "indication": report.indication,
        "comparison": report.comparison,
        "all_image_ids": "|".join(image.image_id for image in report.images),
        "image_count": str(len(report.images)),
        "selected_view": selected.selected_view if selected else "",
        "missing_image_path": str(image_path is None).lower(),
        "source_xml": str(report.source_xml),
    }


def write_reports_csv(rows: list[dict[str, str]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def prepare_iu_xray(
    reports_dir: Path,
    images_dir: Path,
    output_csv: Path,
    allow_missing_images: bool = False,
) -> list[dict[str, str]]:
    logger = get_logger("prepare_iu_xray")
    xml_files = sorted(reports_dir.rglob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML reports found under {reports_dir}")

    parsed_reports = [parse_report(xml_path, images_dir) for xml_path in xml_files]
    candidate_rows = [report_to_row(report) for report in parsed_reports if report.target_report]
    rows = [
        row
        for row in candidate_rows
        if allow_missing_images or row["missing_image_path"] == "false"
    ]
    write_reports_csv(rows, output_csv)

    empty_report_count = sum(1 for report in parsed_reports if not report.target_report)
    no_image_count = sum(1 for report in parsed_reports if not report.images)
    missing_path_count = sum(1 for row in candidate_rows if row["missing_image_path"] == "true")
    skipped_missing_path_count = len(candidate_rows) - len(rows)
    duplicate_study_count = len(rows) - len({row["study_id"] for row in rows})
    total_image_refs = sum(len(report.images) for report in parsed_reports)

    logger.info("XML reports read: %d", len(xml_files))
    logger.info("Rows written: %d", len(rows))
    logger.info("Study count: %d", len({row["study_id"] for row in rows}))
    logger.info("Referenced image count: %d", total_image_refs)
    logger.info("Empty report count: %d", empty_report_count)
    logger.info("Reports with no parentImage: %d", no_image_count)
    logger.info("Rows with missing selected image path: %d", missing_path_count)
    logger.info("Rows skipped because selected image path is missing: %d", skipped_missing_path_count)
    logger.info("Duplicate study rows: %d", duplicate_study_count)

    if duplicate_study_count:
        logger.warning("Duplicate study IDs detected. Check source XML IDs before splitting.")
    if missing_path_count and allow_missing_images:
        logger.warning("Some selected images are missing on disk. Check data/raw/images extraction.")
    elif missing_path_count:
        logger.warning("Rows with missing selected image path were excluded from the CSV.")

    for index, row in enumerate(rows[:3], start=1):
        logger.info(
            "Example %d | study_id=%s | image_id=%s | target_report=%s",
            index,
            row["study_id"],
            row["image_id"],
            row["target_report"][:240],
        )

    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare IU X-Ray image/report pairs from OpenI XML files.")
    parser.add_argument("--reports-dir", type=Path, default=Path("data/raw/reports"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/raw/images"))
    parser.add_argument("--output-csv", type=Path, default=Path("data/processed/reports.csv"))
    parser.add_argument("--allow-missing-images", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        prepare_iu_xray(
            args.reports_dir,
            args.images_dir,
            args.output_csv,
            allow_missing_images=args.allow_missing_images,
        )
    except Exception as exc:
        logger = get_logger("prepare_iu_xray")
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

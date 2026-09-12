from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.mimic_cxr import audit_official_split, read_official_split, select_studies
from src.utils.config import resolve_project_path
from src.utils.logger import get_logger


def build_subset_paths(
    official_split_csv: Path,
    studies_per_split: int,
) -> tuple[list[str], dict[str, int]]:
    if studies_per_split <= 0:
        raise ValueError("studies_per_split must be positive.")
    rows = read_official_split(official_split_csv)
    audit_official_split(rows)
    selected = select_studies(rows, studies_per_split)
    paths: list[str] = []
    counts: dict[str, int] = {}
    for split, studies in selected.items():
        counts[split] = len(studies)
        for study_rows in studies:
            for row in sorted(study_rows, key=lambda value: value["dicom_id"]):
                subject = row["subject_id"]
                paths.append(
                    f"files/p{subject[:2]}/p{subject}/s{row['study_id']}/{row['dicom_id']}.jpg"
                )
    return paths, counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select a split-aware MIMIC-CXR JPG subset.")
    parser.add_argument(
        "--official-split-csv",
        type=Path,
        default=Path("data/raw/mimic-cxr-2.0.0-split.csv.gz"),
    )
    parser.add_argument("--studies-per-split", type=int, default=16)
    parser.add_argument(
        "--output-list",
        type=Path,
        default=Path("data/mimic_cxr/subset_image_paths.txt"),
    )
    parser.add_argument(
        "--manifest-json",
        type=Path,
        default=Path("data/mimic_cxr/subset_manifest.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = get_logger("select_mimic_subset")
    try:
        output_list = resolve_project_path(args.output_list, PROJECT_ROOT)
        manifest_json = resolve_project_path(args.manifest_json, PROJECT_ROOT)
        paths, counts = build_subset_paths(
            resolve_project_path(args.official_split_csv, PROJECT_ROOT),
            args.studies_per_split,
        )
        output_list.parent.mkdir(parents=True, exist_ok=True)
        output_list.write_text("\n".join(paths) + "\n", encoding="utf-8")
        manifest_json.parent.mkdir(parents=True, exist_ok=True)
        manifest_json.write_text(
            json.dumps(
                {
                    "studies_per_split": args.studies_per_split,
                    "selected_study_counts": counts,
                    "image_count": len(paths),
                    "official_split_csv": str(args.official_split_csv),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        logger.info("Selected studies: %s", counts)
        logger.info("Image paths: %d", len(paths))
        logger.info("Wrote %s and %s", output_list, manifest_json)
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

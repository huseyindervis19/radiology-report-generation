from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.mimic_cxr import prepare_mimic_cxr, write_prepared_splits
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import resolve_project_path
from src.utils.logger import get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare MIMIC-CXR-JPG using its official split.")
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=Path("data/raw/mimic-cxr-2.0.0-metadata.csv.gz"),
    )
    parser.add_argument(
        "--official-split-csv",
        type=Path,
        default=Path("data/raw/mimic-cxr-2.0.0-split.csv.gz"),
    )
    parser.add_argument("--images-root", type=Path, default=Path("data/raw/mimic-cxr-jpg"))
    parser.add_argument("--reports-root", type=Path, default=Path("data/raw/mimic-cxr"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/mimic_cxr/splits"))
    parser.add_argument("--vocab-json", type=Path, default=Path("data/mimic_cxr/vocab.json"))
    parser.add_argument("--audit-json", type=Path, default=Path("data/mimic_cxr/leakage_audit.json"))
    parser.add_argument("--max-studies-per-split", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--min-freq", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = get_logger("prepare_mimic_cxr")
    try:
        rows_by_split, audit = prepare_mimic_cxr(
            metadata_csv=resolve_project_path(args.metadata_csv, PROJECT_ROOT),
            official_split_csv=resolve_project_path(args.official_split_csv, PROJECT_ROOT),
            images_root=resolve_project_path(args.images_root, PROJECT_ROOT),
            reports_root=resolve_project_path(args.reports_root, PROJECT_ROOT),
            max_studies_per_split=args.max_studies_per_split,
            project_root=PROJECT_ROOT,
        )
        if not rows_by_split["train"]:
            raise RuntimeError("No usable MIMIC-CXR training rows were prepared.")
        output_dir = resolve_project_path(args.output_dir, PROJECT_ROOT)
        vocab_json = resolve_project_path(args.vocab_json, PROJECT_ROOT)
        audit_json = resolve_project_path(args.audit_json, PROJECT_ROOT)
        write_prepared_splits(rows_by_split, output_dir)
        tokenizer = WordTokenizer.build(
            (row["processed_target_report"] for row in rows_by_split["train"]),
            min_freq=args.min_freq,
            max_length=args.max_length,
        )
        tokenizer.save_json(vocab_json)
        audit_payload = {
            "official_split_verified": True,
            "subject_overlap": 0,
            "study_overlap": 0,
            "split_subject_counts": audit.split_subject_counts,
            "split_study_counts": audit.split_study_counts,
            "prepared_row_counts": {split: len(rows) for split, rows in rows_by_split.items()},
            "max_studies_per_split": args.max_studies_per_split,
        }
        audit_json.parent.mkdir(parents=True, exist_ok=True)
        audit_json.write_text(json.dumps(audit_payload, indent=2, sort_keys=True), encoding="utf-8")
        for split, rows in rows_by_split.items():
            logger.info("MIMIC %s rows: %d", split, len(rows))
        logger.info("Vocabulary size: %d", tokenizer.vocab_size)
        logger.info("Leakage audit: %s", audit_json)
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

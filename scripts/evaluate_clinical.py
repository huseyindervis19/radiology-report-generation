from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics.clinical import (
    CHEXPERT_OBSERVATIONS,
    ClinicalExample,
    JsonClinicalLabelExtractor,
    UnavailableClinicalLabeler,
    evaluate_labeled_examples,
)
from src.utils.logger import get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate generated reports with clinical observation labels.")
    parser.add_argument("--pairs-csv", type=Path, default=Path("outputs/generated_reports/baseline_test_pairs.csv"))
    parser.add_argument("--labels-json", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/metrics/baseline_clinical.json"))
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/metrics/baseline_clinical.csv"))
    return parser.parse_args()


def read_examples(path: Path) -> list[ClinicalExample]:
    if not path.exists():
        raise FileNotFoundError(f"Generated/reference pairs CSV not found: {path}")
    with path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    return [
        ClinicalExample(
            study_id=row["study_id"],
            image_id=row["image_id"],
            generated=row["generated"],
            reference=row["reference"],
        )
        for row in rows
    ]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_summary_csv(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "status",
                "num_examples",
                "micro_precision",
                "micro_recall",
                "micro_f1",
                "macro_precision",
                "macro_recall",
                "macro_f1",
            ],
        )
        writer.writeheader()
        metrics = payload.get("metrics") or {}
        micro = metrics.get("micro") or {}
        macro = metrics.get("macro") or {}
        writer.writerow(
            {
                "status": payload["status"],
                "num_examples": payload["num_examples"],
                "micro_precision": micro.get("precision"),
                "micro_recall": micro.get("recall"),
                "micro_f1": micro.get("f1"),
                "macro_precision": macro.get("precision"),
                "macro_recall": macro.get("recall"),
                "macro_f1": macro.get("f1"),
            }
        )


def evaluate_clinical(args: argparse.Namespace) -> dict[str, Any]:
    logger = get_logger("evaluate_clinical")
    examples = read_examples(args.pairs_csv)
    if args.labels_json is None:
        reason = (
            "Official clinical label extraction backend is not configured. "
            "No rule-based or fake fallback labels were generated."
        )
        UnavailableClinicalLabeler(reason)
        payload = {
            "status": "labeler_unavailable",
            "pairs_csv": str(args.pairs_csv),
            "num_examples": len(examples),
            "observations": CHEXPERT_OBSERVATIONS,
            "metrics": None,
            "todo": [
                "Configure an official CheXpert-style labeler or provide precomputed labels via --labels-json.",
                "Re-run this script to compute micro and macro Precision/Recall/F1.",
            ],
            "reason": reason,
        }
        write_json(args.output_json, payload)
        write_summary_csv(args.output_csv, payload)
        logger.warning(reason)
        logger.info("Wrote %s", args.output_json)
        logger.info("Wrote %s", args.output_csv)
        return payload

    extractor = JsonClinicalLabelExtractor(args.labels_json)
    metrics = evaluate_labeled_examples(examples, extractor)
    payload = {
        "status": "complete",
        "pairs_csv": str(args.pairs_csv),
        "labels_json": str(args.labels_json),
        "num_examples": len(examples),
        "observations": CHEXPERT_OBSERVATIONS,
        "metrics": metrics,
    }
    write_json(args.output_json, payload)
    write_summary_csv(args.output_csv, payload)
    logger.info("Clinical metrics: micro=%s macro=%s", metrics["micro"], metrics["macro"])
    logger.info("Wrote %s", args.output_json)
    logger.info("Wrote %s", args.output_csv)
    return payload


def main() -> int:
    args = parse_args()
    logger = get_logger("evaluate_clinical")
    try:
        payload = evaluate_clinical(args)
        print(f"status: {payload['status']}")
        print(f"num_examples: {payload['num_examples']}")
        if payload.get("metrics"):
            print(f"micro: {payload['metrics']['micro']}")
            print(f"macro: {payload['metrics']['macro']}")
        else:
            print(payload["reason"])
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

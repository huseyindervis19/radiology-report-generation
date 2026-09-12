import csv
from pathlib import Path
from types import SimpleNamespace

from scripts.evaluate_clinical import evaluate_clinical


def write_pairs(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["study_id", "image_id", "generated", "reference"])
        writer.writeheader()
        writer.writerow(
            {
                "study_id": "S1",
                "image_id": "I1",
                "generated": "no acute findings",
                "reference": "no acute cardiopulmonary findings",
            }
        )


def test_evaluate_clinical_without_labeler_writes_explicit_todo(tmp_path: Path):
    pairs_csv = tmp_path / "pairs.csv"
    output_json = tmp_path / "clinical.json"
    output_csv = tmp_path / "clinical.csv"
    write_pairs(pairs_csv)

    payload = evaluate_clinical(
        SimpleNamespace(
            pairs_csv=pairs_csv,
            labels_json=None,
            output_json=output_json,
            output_csv=output_csv,
        )
    )

    assert payload["status"] == "labeler_unavailable"
    assert payload["metrics"] is None
    assert "No rule-based or fake fallback" in payload["reason"]
    assert output_json.exists()
    assert output_csv.exists()

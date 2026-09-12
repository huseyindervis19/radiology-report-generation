from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from scripts.evaluate_ramt import (
    COMPARISON_FIELDS,
    baseline_comparison_row,
    evaluate_clinical,
    ghfe_comparison_row,
    load_ramt_weights,
    ramt_comparison_row,
    write_csv,
)
from src.models.ramt.student import RAMTStudent
from src.models.ramt.teacher import RAMTTeacher


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Conv2d(3, 4, 1)
        self.decoder = nn.Conv2d(4, 4, 1)


def test_load_ramt_weights_selects_student_or_teacher_state() -> None:
    student = RAMTStudent(TinyModel())
    teacher = RAMTTeacher(TinyModel())
    student_state = student.state_dict()
    teacher_state = teacher.state_dict()
    for value in student_state.values():
        if torch.is_floating_point(value):
            value.fill_(2.0)
    for value in teacher_state.values():
        if torch.is_floating_point(value):
            value.fill_(3.0)
    checkpoint = {"student_state_dict": student_state, "teacher_state_dict": teacher_state}

    loaded_student = RAMTStudent(TinyModel())
    loaded_teacher = RAMTTeacher(TinyModel())
    load_ramt_weights(loaded_student, checkpoint, "student")
    load_ramt_weights(loaded_teacher, checkpoint, "teacher")

    assert next(loaded_student.parameters()).mean().item() == pytest.approx(2.0)
    assert next(loaded_teacher.parameters()).mean().item() == pytest.approx(3.0)
    assert all(not parameter.requires_grad for parameter in loaded_teacher.parameters())


def test_load_ramt_weights_reports_missing_selected_state() -> None:
    with pytest.raises(KeyError, match="teacher_state_dict"):
        load_ramt_weights(RAMTTeacher(TinyModel()), {"student_state_dict": {}}, "teacher")


def test_clinical_metrics_are_explicitly_unavailable_without_labeler() -> None:
    rows = [{"study_id": "S1", "image_id": "I1", "generated": "normal", "reference": "normal"}]

    result = evaluate_clinical(rows, labels_json=None)

    assert result["status"] == "labeler_unavailable"
    assert result["precision"] is None
    assert "No rule-based or fake fallback" in result["reason"]


def test_clinical_metrics_use_provided_labels(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        json.dumps({"S1": {"generated": ["Cardiomegaly"], "reference": ["Cardiomegaly"]}}),
        encoding="utf-8",
    )
    rows = [{"study_id": "S1", "image_id": "I1", "generated": "report", "reference": "reference"}]

    result = evaluate_clinical(rows, labels_path)

    assert result["status"] == "complete"
    assert result["precision"] == result["recall"] == result["f1"] == 1.0


def test_comparison_table_contains_baseline_ghfe_and_ramt(tmp_path: Path) -> None:
    baseline_nlg = tmp_path / "baseline.json"
    baseline_clinical = tmp_path / "clinical.json"
    ghfe_csv = tmp_path / "ghfe.csv"
    comparison_csv = tmp_path / "comparison.csv"
    baseline_nlg.write_text(
        json.dumps({"checkpoint": "baseline.pt", "num_examples": 2, "empty_generation_count": 0, "metrics": {"bleu_1": 0.1}}),
        encoding="utf-8",
    )
    baseline_clinical.write_text(json.dumps({"status": "labeler_unavailable", "metrics": None}), encoding="utf-8")
    with ghfe_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["variant", "bleu_1", "clinical_status"])
        writer.writeheader()
        writer.writerow({"variant": "v_ge_se", "bleu_1": 0.2, "clinical_status": "labeler_unavailable"})
    payload = {
        "evaluated_weights": "teacher",
        "num_examples": 2,
        "empty_generation_count": 0,
        "nlg_metrics": {field: 0.3 for field in COMPARISON_FIELDS if field in {"bleu_1", "bleu_2", "bleu_3", "bleu_4", "meteor", "rouge_l"}},
        "clinical": {"status": "labeler_unavailable", "precision": None, "recall": None, "f1": None},
        "checkpoint": "ramt.pt",
    }
    rows = [
        baseline_comparison_row(baseline_nlg, baseline_clinical),
        ghfe_comparison_row(ghfe_csv),
        ramt_comparison_row(payload, tmp_path / "ramt.json"),
    ]

    write_csv(comparison_csv, rows, COMPARISON_FIELDS)

    with comparison_csv.open(newline="", encoding="utf-8") as csv_file:
        written = list(csv.DictReader(csv_file))
    assert [row["model"] for row in written] == ["baseline", "ghfe", "ramt"]
    assert written[2]["evaluated_weights"] == "teacher"

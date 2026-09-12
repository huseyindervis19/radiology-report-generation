from __future__ import annotations

import csv
import json
from pathlib import Path

from src.visualization.metrics import (
    generate_evaluation_visualizations,
    generate_training_visualizations,
    write_training_history,
)


def training_history() -> list[dict[str, float | int]]:
    return [
        {
            "epoch": epoch,
            "total": 4.0 / epoch,
            "Ls": 3.5 / epoch,
            "Lr": 0.2,
            "Li": 0.5,
            "lambda": min(epoch / 2, 1.0),
            "beta": 0.2,
            "val_loss": 3.0 / epoch,
            "optimizer_steps": epoch * 10,
            "ema_steps": epoch * 10,
        }
        for epoch in (1, 2)
    ]


def test_training_outputs_are_written_as_data_and_independent_figures(tmp_path: Path) -> None:
    csv_path, json_path = write_training_history(training_history(), tmp_path / "metrics")
    figures = generate_training_visualizations(training_history(), tmp_path / "figures")

    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert [row["epoch"] for row in rows] == ["1", "2"]
    assert len(json.loads(json_path.read_text(encoding="utf-8"))["epochs"]) == 2
    assert {path.name for path in figures} == {
        "training_loss_overview.png",
        "consistency_tracking.png",
        "optimization_progress.png",
    }
    assert all(path.stat().st_size > 1_000 for path in figures)


def test_evaluation_outputs_include_unavailable_clinical_status(tmp_path: Path) -> None:
    payload = {
        "evaluated_weights": "teacher",
        "num_examples": 10,
        "empty_generation_count": 1,
        "nlg_metrics": {
            "bleu_1": 0.3,
            "bleu_2": 0.2,
            "bleu_3": 0.15,
            "bleu_4": 0.1,
            "meteor": 0.25,
            "rouge_l": 0.32,
        },
        "clinical": {"precision": None, "recall": None, "f1": None},
    }
    comparison = [{"model": "ramt", "bleu_4": 0.1, "meteor": 0.25, "rouge_l": 0.32}]

    figures = generate_evaluation_visualizations(payload, comparison, tmp_path / "evaluation")

    assert {path.name for path in figures} == {
        "nlg_metrics.png",
        "clinical_metrics.png",
        "generation_summary.png",
        "model_comparison.png",
    }
    assert all(path.stat().st_size > 1_000 for path in figures)

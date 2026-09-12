from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.run_beta_sensitivity import (
    CSV_FIELDS,
    DEFAULT_BETAS,
    beta_slug,
    plot_beta_metric,
    resolve_budget,
    validate_betas,
    validate_budget,
)
from scripts.evaluate_ramt import write_csv, write_json


def test_default_beta_grid_matches_phase_20() -> None:
    assert DEFAULT_BETAS == [0.05, 0.2, 1.0, 5.0, 20.0]
    assert [beta_slug(value) for value in DEFAULT_BETAS] == [
        "beta_0p05",
        "beta_0p2",
        "beta_1",
        "beta_5",
        "beta_20",
    ]


def test_beta_and_budget_validation() -> None:
    assert validate_betas(DEFAULT_BETAS) == DEFAULT_BETAS
    with pytest.raises(ValueError, match="positive"):
        validate_betas([0.0, 0.2])
    with pytest.raises(ValueError, match="unique"):
        validate_betas([0.2, 0.2])
    with pytest.raises(ValueError, match="positive"):
        validate_budget({"epochs": 0})


def test_resolve_budget_uses_shared_config_defaults() -> None:
    args = SimpleNamespace(
        epochs=None,
        accumulation_steps=None,
        max_train_batches=None,
        max_val_batches=None,
        max_eval_batches=None,
        generation_max_length=None,
    )
    config = {
        "sensitivity": {
            "epochs": 1,
            "accumulation_steps": 1,
            "max_train_batches": 2,
            "max_val_batches": 3,
            "max_eval_batches": 4,
            "generation_max_length": 16,
        }
    }

    budget = resolve_budget(args, config)

    assert budget == {
        "epochs": 1,
        "accumulation_steps": 1,
        "max_train_batches": 2,
        "max_val_batches": 3,
        "max_eval_batches": 4,
        "generation_max_length": 16,
    }


def test_snapshot_and_csv_writers_preserve_beta_metadata(tmp_path: Path) -> None:
    snapshot = tmp_path / "beta_0p2.json"
    output_csv = tmp_path / "beta_sensitivity.csv"
    row = {field: None for field in CSV_FIELDS}
    row.update({"beta": 0.2, "seed": 42, "rouge_l": 0.1, "clinical_status": "labeler_unavailable"})

    write_json(snapshot, {"beta": 0.2, "seed": 42, "budget": {"epochs": 1}})
    write_csv(output_csv, [row], CSV_FIELDS)

    assert json.loads(snapshot.read_text(encoding="utf-8"))["budget"]["epochs"] == 1
    with output_csv.open(newline="", encoding="utf-8") as csv_file:
        written = next(csv.DictReader(csv_file))
    assert written["beta"] == "0.2"
    assert written["seed"] == "42"
    assert written["f1"] == ""


def test_plots_are_independent_files_and_support_unavailable_f1(tmp_path: Path) -> None:
    rows = [
        {"beta": beta, "rouge_l": index / 10.0, "f1": None}
        for index, beta in enumerate(DEFAULT_BETAS, start=1)
    ]
    rouge_path = tmp_path / "rouge.png"
    f1_path = tmp_path / "f1.png"

    plot_beta_metric(rows, "rouge_l", rouge_path)
    plot_beta_metric(rows, "f1", f1_path)

    assert rouge_path.exists() and rouge_path.stat().st_size > 0
    assert f1_path.exists() and f1_path.stat().st_size > 0
    assert rouge_path.read_bytes() != f1_path.read_bytes()

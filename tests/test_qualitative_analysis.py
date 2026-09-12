from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from scripts.run_qualitative_analysis import select_dataset_indices
from src.visualization.qualitative import (
    QualitativeSample,
    assign_relative_outcomes,
    observation_candidate_flags,
    render_qualitative_sample,
    sample_to_manifest_row,
    smooth_attention_map,
)


def test_random_dataset_selection_is_unique_and_reproducible() -> None:
    first = select_dataset_indices(100, 10, 0, True, 2026)
    second = select_dataset_indices(100, 10, 0, True, 2026)

    assert first == second
    assert len(first) == len(set(first)) == 10
    assert first != list(range(10))


def test_relative_outcomes_split_successful_and_failed() -> None:
    outcomes = assign_relative_outcomes([0.1, 0.5, 0.2, 0.0, 0.4])

    assert outcomes == ["failed", "successful", "successful", "failed", "successful"]
    assert outcomes.count("successful") == 3
    assert outcomes.count("failed") == 2


def test_observation_flags_are_set_differences() -> None:
    flags = observation_candidate_flags(
        {"Cardiomegaly", "Pleural Effusion"},
        {"Cardiomegaly", "Pneumothorax"},
    )

    assert flags["hallucination_candidates"] == ["Pneumothorax"]
    assert flags["missed_abnormality_candidates"] == ["Pleural Effusion"]


def test_smooth_attention_map_upsamples_without_block_artifacts() -> None:
    attention = np.zeros((7, 7), dtype=np.float32)
    attention[3, 3] = 1.0

    smoothed = smooth_attention_map(attention, (70, 84, 3))

    assert smoothed.shape == (70, 84)
    assert float(smoothed.min()) >= 0.0
    assert float(smoothed.max()) <= 1.0
    assert smoothed[35, 42] > smoothed[0, 0]
    assert np.unique(smoothed).size > attention.size


def test_render_qualitative_sample_and_manifest(tmp_path: Path) -> None:
    image_path = tmp_path / "xray.png"
    Image.fromarray(np.full((64, 64), 120, dtype=np.uint8)).save(image_path)
    flags = {
        model: {
            "hallucination_candidates": ["Pneumothorax"] if model == "baseline" else [],
            "missed_abnormality_candidates": ["Pleural Effusion"],
        }
        for model in ("baseline", "ghfe", "ramt")
    }
    sample = QualitativeSample(
        study_id="S1",
        image_id="I1",
        image_path=image_path,
        reference="Small pleural effusion.",
        baseline_report="Pneumothorax.",
        ghfe_report="No acute finding.",
        ramt_report="No acute finding.",
        ramt_rouge_l=0.1,
        outcome="failed",
        attention_map=np.arange(49, dtype=np.float32).reshape(7, 7),
        active_nodes=[("Pleural Effusion", 0.2), ("Cardiomegaly", 0.1)],
        active_adjacency=np.array([[1.0, 0.3], [0.3, 1.0]], dtype=np.float32),
        flags=flags,
    )
    output_path = tmp_path / "failed" / "sample.png"

    render_qualitative_sample(sample, output_path)
    row = sample_to_manifest_row(sample, output_path)

    assert output_path.exists() and output_path.stat().st_size > 0
    with Image.open(output_path) as rendered:
        assert rendered.width > rendered.height
        rendered.verify()
    assert row["outcome"] == "failed"
    assert row["active_nodes"][0]["name"] == "Pleural Effusion"
    assert row["baseline_hallucination_candidates"] == ["Pneumothorax"]

import json
from pathlib import Path

import pytest

from src.metrics.clinical import (
    CHEXPERT_OBSERVATIONS,
    ClinicalExample,
    JsonClinicalLabelExtractor,
    UnavailableClinicalLabeler,
    evaluate_labeled_examples,
    precision_recall_f1,
)


def test_chexpert_observation_set_has_14_classes():
    assert len(CHEXPERT_OBSERVATIONS) == 14
    assert "Cardiomegaly" in CHEXPERT_OBSERVATIONS
    assert "Pleural Effusion" in CHEXPERT_OBSERVATIONS


def test_precision_recall_f1_for_sets():
    scores = precision_recall_f1(
        predicted={"Cardiomegaly", "Pneumothorax"},
        reference={"Cardiomegaly", "Pleural Effusion"},
    )

    assert scores["precision"] == 0.5
    assert scores["recall"] == 0.5
    assert scores["f1"] == 0.5


def test_json_label_extractor_and_micro_macro_metrics(tmp_path: Path):
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        json.dumps(
            {
                "S1": {
                    "generated": ["Cardiomegaly"],
                    "reference": ["Cardiomegaly", "Pleural Effusion"],
                },
                "S2|I2": {
                    "generated": ["Pneumothorax"],
                    "reference": ["Pneumothorax"],
                },
            }
        ),
        encoding="utf-8",
    )
    examples = [
        ClinicalExample("S1", "I1", "generated one", "reference one"),
        ClinicalExample("S2", "I2", "generated two", "reference two"),
    ]

    metrics = evaluate_labeled_examples(examples, JsonClinicalLabelExtractor(labels_path))

    assert metrics["num_examples"] == 2
    assert metrics["micro"]["precision"] == 1.0
    assert metrics["micro"]["recall"] == 2 / 3
    assert round(metrics["micro"]["f1"], 6) == round(0.8, 6)
    assert metrics["per_observation"]["Cardiomegaly"]["tp"] == 1
    assert metrics["per_observation"]["Pleural Effusion"]["fn"] == 1


def test_json_label_extractor_rejects_unknown_observations(tmp_path: Path):
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps({"S1": {"generated": ["Fake Disease"], "reference": []}}), encoding="utf-8")
    extractor = JsonClinicalLabelExtractor(labels_path)

    with pytest.raises(ValueError, match="Unknown clinical observations"):
        extractor.extract("text", "S1", "I1", "generated")


def test_unavailable_labeler_does_not_generate_fake_labels():
    extractor = UnavailableClinicalLabeler("missing official labeler")

    with pytest.raises(RuntimeError, match="missing official labeler"):
        extractor.extract("cardiomegaly", "S1", "I1", "generated")

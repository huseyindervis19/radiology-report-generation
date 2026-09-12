from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


CHEXPERT_OBSERVATIONS = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]


@dataclass(frozen=True)
class ClinicalExample:
    study_id: str
    image_id: str
    generated: str
    reference: str


class ClinicalLabelExtractor(ABC):
    """Interface for clinical observation extraction backends."""

    observations = CHEXPERT_OBSERVATIONS

    @abstractmethod
    def extract(self, report: str, study_id: str, image_id: str, report_kind: str) -> set[str]:
        raise NotImplementedError


class UnavailableClinicalLabeler(ClinicalLabelExtractor):
    def __init__(self, reason: str) -> None:
        self.reason = reason

    def extract(self, report: str, study_id: str, image_id: str, report_kind: str) -> set[str]:
        raise RuntimeError(self.reason)


class JsonClinicalLabelExtractor(ClinicalLabelExtractor):
    """Load precomputed labels from JSON without inventing clinical findings."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.labels = json.loads(self.path.read_text(encoding="utf-8"))

    def extract(self, report: str, study_id: str, image_id: str, report_kind: str) -> set[str]:
        key = f"{study_id}|{image_id}"
        record = self.labels.get(key, self.labels.get(study_id))
        if record is None:
            return set()
        labels = record.get(report_kind, [])
        unknown = sorted(set(labels) - set(CHEXPERT_OBSERVATIONS))
        if unknown:
            raise ValueError(f"Unknown clinical observations in {self.path}: {unknown}")
        return set(labels)


def precision_recall_f1(predicted: Iterable[str], reference: Iterable[str]) -> dict[str, float]:
    predicted_set = set(predicted)
    reference_set = set(reference)
    tp = len(predicted_set & reference_set)
    fp = len(predicted_set - reference_set)
    fn = len(reference_set - predicted_set)
    return precision_recall_f1_from_counts(tp, fp, fn)


def precision_recall_f1_from_counts(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_labeled_examples(
    examples: list[ClinicalExample],
    extractor: ClinicalLabelExtractor,
) -> dict[str, Any]:
    per_example = []
    totals = {observation: {"tp": 0, "fp": 0, "fn": 0} for observation in CHEXPERT_OBSERVATIONS}

    for example in examples:
        generated_labels = extractor.extract(example.generated, example.study_id, example.image_id, "generated")
        reference_labels = extractor.extract(example.reference, example.study_id, example.image_id, "reference")
        scores = precision_recall_f1(generated_labels, reference_labels)
        per_example.append(
            {
                "study_id": example.study_id,
                "image_id": example.image_id,
                "generated_observations": sorted(generated_labels),
                "reference_observations": sorted(reference_labels),
                **scores,
            }
        )
        for observation in CHEXPERT_OBSERVATIONS:
            predicted = observation in generated_labels
            expected = observation in reference_labels
            if predicted and expected:
                totals[observation]["tp"] += 1
            elif predicted and not expected:
                totals[observation]["fp"] += 1
            elif not predicted and expected:
                totals[observation]["fn"] += 1

    micro_tp = sum(counts["tp"] for counts in totals.values())
    micro_fp = sum(counts["fp"] for counts in totals.values())
    micro_fn = sum(counts["fn"] for counts in totals.values())
    micro = precision_recall_f1_from_counts(micro_tp, micro_fp, micro_fn)

    per_observation = {
        observation: {
            **counts,
            **precision_recall_f1_from_counts(counts["tp"], counts["fp"], counts["fn"]),
        }
        for observation, counts in totals.items()
    }
    macro = {
        metric: sum(per_observation[observation][metric] for observation in CHEXPERT_OBSERVATIONS) / len(CHEXPERT_OBSERVATIONS)
        for metric in ("precision", "recall", "f1")
    }
    return {
        "num_examples": len(examples),
        "micro": micro,
        "macro": macro,
        "per_observation": per_observation,
        "per_example": per_example,
    }

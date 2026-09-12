import csv
from pathlib import Path

import torch

from scripts.run_ghfe_ablation import ABLATION_VARIANTS, clinical_summary, write_csv, write_json


def test_ablation_variants_cover_expected_feature_sets():
    variants = {variant.name: variant for variant in ABLATION_VARIANTS}

    assert list(variants) == ["v", "v_ge", "v_se", "v_ge_se"]
    assert variants["v"].use_visual and not variants["v"].use_graph and not variants["v"].use_semantic
    assert variants["v_ge"].use_graph and not variants["v_ge"].use_semantic
    assert variants["v_se"].use_semantic and not variants["v_se"].use_graph
    assert variants["v_ge_se"].use_graph and variants["v_ge_se"].use_semantic


def test_clinical_summary_without_labeler_does_not_fake_scores():
    rows = [
        {
            "study_id": "S1",
            "image_id": "I1",
            "generated": "no acute disease",
            "reference": "no acute cardiopulmonary abnormality",
        }
    ]

    status, metrics, note = clinical_summary(rows, labels_json=None)

    assert status == "labeler_unavailable"
    assert metrics == {"precision": None, "recall": None, "f1": None}
    assert "no fake clinical labels" in note


def test_ablation_writers_create_csv_and_json(tmp_path: Path):
    csv_path = tmp_path / "ablation.csv"
    json_path = tmp_path / "config.json"

    write_csv(csv_path, [{"variant": "v", "bleu_4": 0.1}], ["variant", "bleu_4"])
    write_json(json_path, {"seed": 42, "device": "cpu"})

    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert rows == [{"variant": "v", "bleu_4": "0.1"}]
    assert '"seed": 42' in json_path.read_text(encoding="utf-8")
    assert callable(torch.load)

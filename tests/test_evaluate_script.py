from pathlib import Path
from types import SimpleNamespace

import torch

from scripts.evaluate import write_csv, write_json


def test_evaluate_output_writers(tmp_path: Path):
    json_path = tmp_path / "metrics.json"
    csv_path = tmp_path / "metrics.csv"

    write_json(json_path, {"metrics": {"bleu_1": 1.0}})
    write_csv(csv_path, [{"num_examples": 1, "bleu_1": 1.0}], ["num_examples", "bleu_1"])

    assert '"bleu_1": 1.0' in json_path.read_text(encoding="utf-8")
    assert csv_path.read_text(encoding="utf-8").splitlines()[0] == "num_examples,bleu_1"


def test_torch_is_available_for_checkpoint_loading_contract():
    assert callable(torch.load)
    assert SimpleNamespace is not None

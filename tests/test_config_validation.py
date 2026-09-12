from __future__ import annotations

import copy
from pathlib import Path

import pytest

from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.config_validation import ConfigValidationError, validate_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("schema", "filename"),
    [("baseline", "baseline_m2.yaml"), ("ghfe", "ghfe_m2.yaml"), ("ramt", "ramt_m2.yaml"), ("ramt", "ramt_cuda.yaml")],
)
def test_project_configs_pass_schema_validation(schema: str, filename: str) -> None:
    config = load_yaml_config(PROJECT_ROOT / "configs" / filename, schema=schema)
    assert config["device"] in {"auto", "cuda"}


def test_invalid_ramt_batch_ratio_is_rejected() -> None:
    config = copy.deepcopy(load_yaml_config(PROJECT_ROOT / "configs" / "ramt_m2.yaml"))
    config["ramt"]["unlabeled_per_batch"] = 2

    with pytest.raises(ConfigValidationError, match="must equal"):
        validate_config(config, "ramt")


def test_invalid_decoder_shape_is_rejected() -> None:
    config = copy.deepcopy(load_yaml_config(PROJECT_ROOT / "configs" / "baseline_m2.yaml"))
    config["decoder"]["d_model"] = 255

    with pytest.raises(ConfigValidationError, match="divisible"):
        validate_config(config, "baseline")


def test_project_path_resolution_supports_relative_and_absolute_paths(tmp_path: Path) -> None:
    assert resolve_project_path("configs/example.yaml", tmp_path) == tmp_path / "configs/example.yaml"
    absolute = tmp_path / "absolute.yaml"
    assert resolve_project_path(absolute, PROJECT_ROOT) == absolute

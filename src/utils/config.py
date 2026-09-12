from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(path: Path | str, schema: str | None = None) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open(encoding="utf-8") as config_file:
        data = yaml.safe_load(config_file)
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {config_path}")
    if schema is not None:
        from src.utils.config_validation import validate_config

        validate_config(data, schema)
    return data


def get_nested(config: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    value: Any = config
    for key in dotted_key.split("."):
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def resolve_project_path(path: Path | str, project_root: Path) -> Path:
    """Resolve project-relative CLI/config paths without embedding machine paths."""
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else project_root / candidate

from __future__ import annotations

from typing import Any, Callable


class ConfigValidationError(ValueError):
    """Raised when a project configuration violates its expected schema."""


def _get(config: dict[str, Any], key: str) -> Any:
    value: Any = config
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ConfigValidationError(f"Missing required config key: {key}")
        value = value[part]
    return value


def _number(config: dict[str, Any], key: str, *, minimum: float | None = None) -> float:
    value = _get(config, key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigValidationError(f"Config key '{key}' must be numeric, got {type(value).__name__}.")
    number = float(value)
    if minimum is not None and number < minimum:
        raise ConfigValidationError(f"Config key '{key}' must be >= {minimum}, got {value}.")
    return number


def _positive_int(config: dict[str, Any], key: str) -> int:
    value = _get(config, key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigValidationError(f"Config key '{key}' must be a positive integer, got {value!r}.")
    return value


def _boolean(config: dict[str, Any], key: str) -> bool:
    value = _get(config, key)
    if not isinstance(value, bool):
        raise ConfigValidationError(f"Config key '{key}' must be boolean, got {type(value).__name__}.")
    return value


def _string(config: dict[str, Any], key: str) -> str:
    value = _get(config, key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigValidationError(f"Config key '{key}' must be a non-empty string.")
    return value


def _common(config: dict[str, Any]) -> None:
    seed = _get(config, "seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ConfigValidationError("Config key 'seed' must be a non-negative integer.")
    device = _string(config, "device").lower()
    if device not in {"auto", "cpu", "mps", "cuda"}:
        raise ConfigValidationError("Config key 'device' must be one of: auto, cpu, mps, cuda.")


def validate_baseline_config(config: dict[str, Any]) -> None:
    _common(config)
    _positive_int(config, "image.size")
    for key in (
        "data.raw_images_dir",
        "data.raw_reports_dir",
        "data.processed_reports_csv",
        "data.splits_dir",
        "data.vocab_json",
        "model.encoder",
    ):
        _string(config, key)
    _boolean(config, "model.pretrained")
    _boolean(config, "model.freeze_encoder")
    d_model = _positive_int(config, "decoder.d_model")
    nhead = _positive_int(config, "decoder.nhead")
    if d_model % nhead:
        raise ConfigValidationError("Config key 'decoder.d_model' must be divisible by 'decoder.nhead'.")
    for key in ("decoder.num_layers", "decoder.dim_feedforward", "decoder.max_length"):
        _positive_int(config, key)
    dropout = _number(config, "decoder.dropout", minimum=0.0)
    if dropout >= 1.0:
        raise ConfigValidationError("Config key 'decoder.dropout' must be < 1.0.")
    for key in ("training.batch_size", "training.accumulation_steps", "training.epochs"):
        _positive_int(config, key)
    workers = _get(config, "training.num_workers")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
        raise ConfigValidationError("Config key 'training.num_workers' must be a non-negative integer.")
    for key in ("training.lr_decoder", "training.lr_encoder", "training.grad_clip_norm"):
        if _number(config, key) <= 0:
            raise ConfigValidationError(f"Config key '{key}' must be positive.")


def validate_ghfe_config(config: dict[str, Any]) -> None:
    _common(config)
    _string(config, "base_config")
    _boolean(config, "ghfe.enabled")
    _positive_int(config, "ghfe.projection_dim")
    _boolean(config, "ghfe.semantic.enabled")
    _positive_int(config, "ghfe.semantic.top_k")
    _boolean(config, "ghfe.graph.enabled")
    _positive_int(config, "ghfe.graph.hidden_dim")
    _number(config, "ghfe.graph.edge_threshold", minimum=0.0)


def validate_ramt_config(config: dict[str, Any]) -> None:
    _common(config)
    _string(config, "base_config")
    _boolean(config, "ramt.enabled")
    ema_alpha = _number(config, "ramt.ema_alpha", minimum=0.0)
    if ema_alpha > 1.0:
        raise ConfigValidationError("Config key 'ramt.ema_alpha' must be <= 1.0.")
    labeled_fraction = _number(config, "ramt.labeled_fraction", minimum=0.0)
    if not 0.0 < labeled_fraction < 1.0:
        raise ConfigValidationError("Config key 'ramt.labeled_fraction' must be in (0, 1).")
    batch_size = _positive_int(config, "ramt.physical_batch_size")
    labeled = _positive_int(config, "ramt.labeled_per_batch")
    unlabeled = _positive_int(config, "ramt.unlabeled_per_batch")
    if labeled + unlabeled != batch_size:
        raise ConfigValidationError(
            "ramt.labeled_per_batch + ramt.unlabeled_per_batch must equal ramt.physical_batch_size."
        )
    _number(config, "consistency.beta", minimum=0.0)
    rampup = _get(config, "consistency.rampup_epochs")
    if isinstance(rampup, bool) or not isinstance(rampup, int) or rampup < 0:
        raise ConfigValidationError("Config key 'consistency.rampup_epochs' must be a non-negative integer.")
    for key in ("consistency.report_weight", "consistency.feature_weight"):
        _number(config, key, minimum=0.0)
    if _number(config, "consistency.report_temperature") <= 0:
        raise ConfigValidationError("Config key 'consistency.report_temperature' must be positive.")
    if _string(config, "consistency.feature_mode") not in {"mse", "correlation"}:
        raise ConfigValidationError("Config key 'consistency.feature_mode' must be mse or correlation.")
    if _string(config, "evaluation.model") not in {"student", "teacher"}:
        raise ConfigValidationError("Config key 'evaluation.model' must be student or teacher.")
    betas = _get(config, "sensitivity.betas")
    if not isinstance(betas, list) or not betas or any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 for value in betas
    ):
        raise ConfigValidationError("Config key 'sensitivity.betas' must be a non-empty list of non-negative numbers.")
    if _positive_int(config, "qualitative.num_examples") < 5:
        raise ConfigValidationError("Config key 'qualitative.num_examples' must be at least 5.")
    if "data" in config:
        if _string(config, "data.dataset") not in {"iu_xray", "mimic_cxr"}:
            raise ConfigValidationError("Config key 'data.dataset' must be iu_xray or mimic_cxr.")
        for key in ("data.splits_dir", "data.vocab_json", "data.graph_tensor"):
            _string(config, key)
        _positive_int(config, "data.image_size")
        workers = _get(config, "data.num_workers")
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
            raise ConfigValidationError("Config key 'data.num_workers' must be a non-negative integer.")
    if "training" in config:
        for key in ("training.epochs", "training.accumulation_steps"):
            _positive_int(config, key)
        for key in ("training.lr_decoder", "training.lr_encoder", "training.grad_clip_norm"):
            if _number(config, key) <= 0:
                raise ConfigValidationError(f"Config key '{key}' must be positive.")
    if "output" in config:
        _string(config, "output.checkpoint_dir")
        _string(config, "output.tensorboard_dir")


VALIDATORS: dict[str, Callable[[dict[str, Any]], None]] = {
    "baseline": validate_baseline_config,
    "ghfe": validate_ghfe_config,
    "ramt": validate_ramt_config,
}


def validate_config(config: dict[str, Any], schema: str) -> None:
    try:
        validator = VALIDATORS[schema]
    except KeyError as exc:
        raise ValueError(f"Unknown config schema: {schema}") from exc
    validator(config)

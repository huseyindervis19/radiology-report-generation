"""Loss modules."""

from src.losses.feature_consistency import (
    FEATURE_CONSISTENCY_MODES,
    FeatureConsistencyConfig,
    FeatureConsistencyLoss,
    correlation_feature_consistency,
    feature_consistency,
    gram_correlation,
    mse_feature_consistency,
    normalize_feature_map,
    validate_feature_consistency_inputs,
)
from src.losses.report_consistency import (
    ReportConsistencyConfig,
    ReportConsistencyLoss,
    report_consistency_loss,
    validate_report_consistency_inputs,
)

__all__ = [
    "FEATURE_CONSISTENCY_MODES",
    "FeatureConsistencyConfig",
    "FeatureConsistencyLoss",
    "ReportConsistencyConfig",
    "ReportConsistencyLoss",
    "correlation_feature_consistency",
    "feature_consistency",
    "gram_correlation",
    "mse_feature_consistency",
    "normalize_feature_map",
    "report_consistency_loss",
    "validate_feature_consistency_inputs",
    "validate_report_consistency_inputs",
]

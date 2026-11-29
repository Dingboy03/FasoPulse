"""fasopulse_evaluation — métriques, accord, baselines et rapport d'évaluation."""
from .agreement import cohen_kappa, pairwise_agreement
from .metrics import (
    LABELS,
    ON_TOPIC,
    accuracy,
    article_errors,
    article_errors_pcc,
    binary_f1,
    bootstrap_ci,
    confusion,
    macro_f1,
    per_class,
)
from .run import build_inputs, evaluate, write_outputs

__version__ = "0.1.0"

__all__ = [
    "LABELS", "ON_TOPIC", "accuracy", "article_errors", "article_errors_pcc", "binary_f1",
    "bootstrap_ci", "build_inputs", "cohen_kappa", "confusion", "evaluate", "macro_f1",
    "pairwise_agreement", "per_class", "write_outputs",
]

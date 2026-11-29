"""fasopulse_common — schéma de données et utilitaires partagés de FasoPulse."""
from .aggregate import (
    Distribution,
    DistributionError,
    EmptyDistributionError,
    SoftDistribution,
    distribution,
    distribution_error,
    soft_distribution,
)
from .inputs import DEFAULT_SEPARATOR, InputVersion, ModelInput, build_input, build_inputs, normalize_text
from .jsonl import iter_jsonl, read_jsonl, write_jsonl
from .schema import (
    POSITIONS,
    SCHEMA_VERSION,
    Annotation,
    Comment,
    Hierarchy,
    Position,
    Post,
    SchemaError,
    Source,
)
from .tree import ThreadError, children_of, compute_depths, group_by_post, index_by_id, validate_thread

__version__ = "0.1.0"

__all__ = [
    "Annotation", "Comment", "DEFAULT_SEPARATOR", "Distribution", "DistributionError",
    "EmptyDistributionError", "Hierarchy", "InputVersion", "ModelInput", "POSITIONS",
    "Position", "Post", "SCHEMA_VERSION", "SchemaError", "SoftDistribution", "Source", "ThreadError",
    "build_input", "build_inputs", "children_of", "compute_depths", "distribution",
    "distribution_error", "group_by_post", "index_by_id", "iter_jsonl", "normalize_text",
    "read_jsonl", "soft_distribution", "validate_thread", "write_jsonl",
]

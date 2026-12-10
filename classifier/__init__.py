from .aggregate import classify  # noqa: F401
from .contracts import Clause, ClassificationResult, CONF_FLOOR, MARGIN, TaskType, Entropy, Label  # noqa: F401
from .embedder import embed, cosine, get_backend, get_dim, warm_up, _hash_embed  # noqa: F401
from .segment import (  # noqa: F401
    segment,
    segment_with_payload,
    split_payload,
    starts_with_task_verb,
)
from .entropy import base_entropy_of, escalate, estimate_tokens  # noqa: F401

__all__ = [
    "classify",
    "Clause",
    "ClassificationResult",
    "CONF_FLOOR",
    "MARGIN",
    "TaskType",
    "Entropy",
    "Label",
    "embed",
    "cosine",
    "get_backend",
    "get_dim",
    "warm_up",
    "_hash_embed",
    "segment",
    "segment_with_payload",
    "split_payload",
    "starts_with_task_verb",
    "base_entropy_of",
    "escalate",
    "estimate_tokens",
]
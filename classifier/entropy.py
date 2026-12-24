"""Per-clause entropy labeling (Phase 2, plan section 4.4.2).

base_entropy: task-type prior (low = summarization/extraction,
high = code_generation, unknown treated as high/conservative).
Length-aware escalation: long inputs escalate low -> high because
processing cost and context risk grow with token count.
Thresholds are initial values; calibrate against Part B's KV/latency
measurements once engines are live (plan note, week 2).
"""
from __future__ import annotations
import hashlib
import os
import requests
from .contracts import Clause, Entropy

TYPE_PRIOR = {
    "summarization": "low",
    "extraction": "low",
    "code_generation": "high",
    # A standalone creative request can be executed directly. When it is
    # combined with another task type, aggregation still produces mixed_intent.
    "creative_writing": "low",
    "unknown": "high",          # conservative fallback
}

# ~4,000 tokens: from report section 6.2 (initial, tunable)
LENGTH_ESCALATION_TOKENS = 4000

_TOKEN_COUNT_MIN_EST = 2000
_TOKEN_COUNT_MAX_EST = 8000
_TOKEN_COUNT_CACHE: dict[str, int] = {}


def _fix_token_gate_enabled() -> bool:
    raw = os.getenv("ROUGE_FIX_TOKEN_GATE")
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


def estimate_tokens(text: str) -> int:
    approx = max(1, len(text) // 4)
    if not _fix_token_gate_enabled():
        return approx
    if not (_TOKEN_COUNT_MIN_EST <= approx <= _TOKEN_COUNT_MAX_EST):
        return approx
    prompt_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cached = _TOKEN_COUNT_CACHE.get(prompt_hash)
    if cached is not None:
        return cached
    api_url = os.getenv("ROUGE_API_URL", "http://127.0.0.1:8000").rstrip("/")
    try:
        resp = requests.post(
            f"{api_url}/token-count",
            json={
                "prompt": text,
                "engine": "INT8",
                "system_prompt": "",
                "reserved_output_tokens": 256,
                "safety_margin_tokens": 128,
            },
            timeout=5,
        )
        resp.raise_for_status()
        real_tokens = int(resp.json()["input_tokens"])
    except Exception:
        return approx
    _TOKEN_COUNT_CACHE[prompt_hash] = real_tokens
    return real_tokens

def base_entropy_of(task_type: str) -> Entropy:
    return TYPE_PRIOR[task_type]

def escalate(base: Entropy, token_count: int) -> Entropy:
    if base == "low" and token_count >= LENGTH_ESCALATION_TOKENS:
        return "high"
    return base

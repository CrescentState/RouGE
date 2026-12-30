"""
decompose.py

Phase 3: Recursive VRAM-Gated Decomposition (core contribution of DAG-C).

Wired up to Person B's Contract 3 FastAPI server:
  - `call_int4_engine`   -> real outgoing HTTP call to /generate (INT4)
  - `call_int8_engine`   -> real fallback HTTP call to /generate (INT8)
  - `get_free_vram_mb`   -> live query to /telemetry (RTX 5050 PyNVML)
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from typing import List, Optional
import requests

from classifier import (
    base_entropy_of,
    classify,
    escalate,
    estimate_tokens,
    segment,
    split_payload,
    starts_with_task_verb,
)
from Setup.generation import CONTEXT_SIZE
from .dag_models import DagNode, ValidatedDag, validate_dag_response

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Server Configuration
# --------------------------------------------------------------------------- #

API_URL = os.getenv("ROUGE_API_URL", "http://127.0.0.1:8000").rstrip("/")


# --------------------------------------------------------------------------- #
# LLM call accounting
# --------------------------------------------------------------------------- #
# Every /generate request in this process increments one counter. The
# benchmark resets it before a run and reads it afterwards, so a run reports
# exactly how many generation calls (planning, leaves, synthesis, fallbacks)
# it made. Token-count requests are tokenizer work, not LLM calls, and are not
# counted.
_LLM_CALLS = 0
_LLM_INPUT_TOKENS = 0
_LLM_OUTPUT_TOKENS = 0
# purpose -> [calls, input_tokens, output_tokens]. Planner cost is a separate
# line item so a benchmark can show whether decomposition paid for its parse.
_LLM_BY_PURPOSE: dict[str, list[int]] = {}
_LLM_CALLS_LOCK = threading.Lock()


def reset_llm_call_count() -> None:
    global _LLM_CALLS, _LLM_INPUT_TOKENS, _LLM_OUTPUT_TOKENS
    with _LLM_CALLS_LOCK:
        _LLM_CALLS = 0
        _LLM_INPUT_TOKENS = 0
        _LLM_OUTPUT_TOKENS = 0
        _LLM_BY_PURPOSE.clear()


def get_llm_call_count() -> int:
    with _LLM_CALLS_LOCK:
        return _LLM_CALLS


def get_llm_token_counts() -> tuple[int, int]:
    """(prompt tokens processed, tokens generated) over all calls in the run."""
    with _LLM_CALLS_LOCK:
        return _LLM_INPUT_TOKENS, _LLM_OUTPUT_TOKENS


def get_llm_call_stats() -> dict[str, tuple[int, int, int]]:
    """Per-purpose (calls, prompt tokens, generated tokens) for the run."""
    with _LLM_CALLS_LOCK:
        return {
            purpose: (values[0], values[1], values[2])
            for purpose, values in _LLM_BY_PURPOSE.items()
        }


def _record_llm_call(purpose: str = "execution") -> None:
    global _LLM_CALLS
    with _LLM_CALLS_LOCK:
        _LLM_CALLS += 1
        _LLM_BY_PURPOSE.setdefault(purpose, [0, 0, 0])[0] += 1


def _record_llm_tokens(
    input_tokens: int, output_tokens: int, purpose: str = "execution"
) -> None:
    global _LLM_INPUT_TOKENS, _LLM_OUTPUT_TOKENS
    with _LLM_CALLS_LOCK:
        _LLM_INPUT_TOKENS += input_tokens
        _LLM_OUTPUT_TOKENS += output_tokens
        entry = _LLM_BY_PURPOSE.setdefault(purpose, [0, 0, 0])
        entry[1] += input_tokens
        entry[2] += output_tokens


def _env_float(name: str) -> float | None:
    raw = os.getenv(name)
    if raw in (None, ""):
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _env_int(name: str) -> int | None:
    raw = os.getenv(name)
    if raw in (None, ""):
        return None
    try:
        return int(raw)
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Live Telemetry - Network Query to Person B's API
# --------------------------------------------------------------------------- #

def get_free_vram_mb() -> float | None:
    """
    Live query to Person B's /telemetry endpoint for free VRAM on GPU 0.
    Returns None when the API endpoint cannot be reached (callers decide
    how to degrade; the UI must show "unreachable", never a fallback number
    as if it were measured).
    """
    try:
        response = requests.get(f"{API_URL}/telemetry", timeout=3)
        response.raise_for_status()
        data = response.json()
        return float(data.get("free_vram_mb", 0.0)) or None
    except Exception as e:
        print(f"[WARN] Live telemetry query to {API_URL} failed ({e})")
        return None


def has_vram_headroom(required_mb: float, safety_margin_mb: float = 512) -> bool:
    free_mb = get_free_vram_mb()
    if free_mb is None:
        return True  # optimistic: plan anyway (documented behavior)
    return free_mb - safety_margin_mb >= required_mb


# --------------------------------------------------------------------------- #
# Engine HTTP Calls (Contract 3 / Fallback)
# --------------------------------------------------------------------------- #

INT4_DAG_SYSTEM_PROMPT = (
    "Split the user request into a minimal JSON DAG of imperative tasks. "
    "Keep every explicit deliverable, never add background work, and never repeat the "
    "parent. Sequential work gets an edge from producer to consumer. Mark a task atomic "
    "when it can be answered directly. Node texts must be specific to the request.\n"
    "Schema (JSON only, no prose):\n"
    '{"nodes": [{"node_id": "n0", "text": "imp_first_task", "intent_type": "simple", '
    '"token_length": 6, "atomic": true}, {"node_id": "n1", "text": "imp_second_task", '
    '"intent_type": "simple", "token_length": 6, "atomic": true}], '
    '"edges": [{"from": "n0", "to": "n1"}]}\n'
    "intent_type is simple, complex, or mixed_intent. atomic is true or false."
)

# GBNF grammar for the planner answer: a compact DAG object with no prose or
# markdown fences, so the parse call can run with a tight token cap.
DAG_JSON_GRAMMAR = r"""
root    ::= "{" ws "\"nodes\"" ws ":" ws nodes ws "," ws "\"edges\"" ws ":" ws edges ws "}"
nodes   ::= "[" ws node (ws "," ws node)* ws "]"
node    ::= "{" ws "\"node_id\"" ws ":" ws string ws "," ws "\"text\"" ws ":" ws string ws "," ws "\"intent_type\"" ws ":" ws intent ws "," ws "\"token_length\"" ws ":" ws integer ws "," ws "\"atomic\"" ws ":" ws boolean ws "}"
edges   ::= "[" ws (edge (ws "," ws edge)*)? ws "]"
edge    ::= "{" ws "\"from\"" ws ":" ws string ws "," ws "\"to\"" ws ":" ws string ws "}"
intent  ::= "\"simple\"" | "\"complex\"" | "\"mixed_intent\""
boolean ::= "true" | "false"
integer ::= [0-9]+
string  ::= "\"" char* "\""
char    ::= [^"\\] | "\\" ["\\/bfnrt]
ws      ::= [ \t\n]*
"""

# Compact DAG JSON: 4 nodes with short texts fit comfortably in 192 tokens.
DAG_PARSE_MAX_TOKENS = 192
# Fixed cost of one planning call: the static directive plus the JSON answer.
# A prompt smaller than this cannot win back the parse overhead, so
# pipeline.py answers it monolithically (break-even check).
PARSE_OVERHEAD_TOKENS = estimate_tokens(INT4_DAG_SYSTEM_PROMPT) + DAG_PARSE_MAX_TOKENS


_GENERIC_TASK_MARKERS = (
    "specific_first_task_from_user_request",
    "specific_dependent_task_from_user_request",
    "imp_first_task",
    "imp_second_task",
    "requested deliverable",
    "first task",
    "dependent task",
    "next task",
)
_ATOMIC_ARTIFACT_TASK = re.compile(
    r"\b(?:write|create|compose|draft|tell|give)\b.*"
    r"\b(?:story|poem|letter|email|essay|article|dialogue|script)\b",
    re.IGNORECASE,
)

FALLBACK_SYSTEM_PROMPT = (
    "Answer every explicit part of the original user request in one coherent, "
    "self-contained response. Follow any requested format, ordering, headings, item "
    "counts, or schema exactly. Produce requested artifacts such as stories, code, "
    "letters, or plans in full, then include any requested analysis or extracted points. "
    "Begin directly and do not discuss routing, DAGs, fallback, or internal processing."
)
_FALLBACK_REMOVED_SENTENCE = (
    " Begin directly and do not discuss routing, DAGs, fallback, or internal processing."
)
FALLBACK_SYSTEM_PROMPT_CLEAN = FALLBACK_SYSTEM_PROMPT.replace(
    _FALLBACK_REMOVED_SENTENCE, ""
)


def get_fallback_system_prompt() -> str:
    """Return FALLBACK_SYSTEM_PROMPT, omitting the meta-prohibition sentence
    when ROUGE_FIX_DIRECT_PROMPT is enabled (default OFF).
    """
    raw = os.getenv("ROUGE_FIX_DIRECT_PROMPT")
    if raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}:
        return FALLBACK_SYSTEM_PROMPT_CLEAN
    return FALLBACK_SYSTEM_PROMPT
FALLBACK_MAX_TOKENS = 1024
# Mixed-intent nodes are capped at this many essential sub-tasks. Mixed
# prompts that combine two deliverables (e.g. summarize + code) rarely need
# more than two; the planner overshoots on compound rewrites, which inflates
# leaf + synthesis cost. Simple/complex nodes keep the planner default.
MIXED_MAX_CHILDREN = 2


def _extract_json_payload(raw_text: str) -> dict:
    """Parse JSON from raw planner output, tolerating markdown fences,
    surrounding prose, and nested objects (balanced-brace scan)."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    if start < 0:
        return json.loads(text)  # no object: surface the decode error
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : index + 1])
    return json.loads(text)  # unbalanced: surface the decode error


def call_int4_engine(
    node_text: str,
    node_id: str,
    request_id: Optional[str] = None,
    max_children: int = 0,
) -> dict:
    """
    Calls the INT4 model over HTTP to decompose a complex/mixed node into a sub-DAG.
    """
    prompt_text = node_text
    if max_children > 0:
        prompt_text = (
            f"{node_text}\n\nCreate one sub-task per explicit deliverable "
            f"(no more than {max_children})."
        )
    payload = {
        "request_id": request_id or f"decompose:{node_id}",
        "baseline_mode": "VRAM-gated",
        "prompt": prompt_text,
        "engine": "INT4",
        "system_prompt": INT4_DAG_SYSTEM_PROMPT,
        # Grammar-constrained JSON + tight cap: no prose, no markdown fences,
        # no runaway planning output.
        "grammar": DAG_JSON_GRAMMAR,
        "max_tokens": DAG_PARSE_MAX_TOKENS,
    }
    temperature = _env_float("ROUGE_TEMPERATURE")
    seed = _env_int("ROUGE_SEED")
    if temperature is not None:
        payload["temperature"] = temperature
    if seed is not None:
        payload["seed"] = seed

    _record_llm_call("planner")
    resp = requests.post(f"{API_URL}/generate", json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    raw_response = data["response"]
    _record_llm_tokens(
        int(data.get("input_tokens", 0)),
        int(data.get("generated_tokens", 0)),
        "planner",
    )

    # Parse and wrap into the Contract 3 Int4Response schema expected by dag_models.py
    dag_dict = _extract_json_payload(raw_response)

    return {
        "status": 200,
        "model": "qwen2.5-1.5b-int4",
        "clause_id": node_id,
        "dag": dag_dict,
    }


@dataclass
class GenerationResult:
    response: str
    input_tokens: int = 0
    generated_tokens: int = 0
    max_tokens_used: int = 0
    context_size: int = CONTEXT_SIZE
    timings: dict = field(default_factory=dict)


@dataclass
class TokenCountResult:
    input_tokens: int
    context_size: int
    safety_margin_tokens: int
    available_output_tokens: int
    reserved_output_tokens: int
    fits: bool


def generate(
    prompt: str,
    *,
    engine: str = "INT8",
    request_id: str = "fallback_int8",
    system_prompt: str = "You are a helpful AI assistant. Answer concisely and solve the prompt fully.",
    max_tokens: int = 512,
    purpose: str = "execution",
    baseline_mode: Optional[str] = None,
    temperature: float | None = None,
    seed: int | None = None,
    min_tokens: int = 0,
    reset_cache: bool = False,
) -> GenerationResult:
    """Execute one prompt on the requested engine (Contract 3 /generate).

    Routing policy lives in pipeline.py: simple work goes to INT4 (cheaper,
    faster), complex work and all synthesis stay on INT8. Both engines serve
    the same Qwen 2.5 1.5B tokenizer, so token budgets are interchangeable.

    Sampling is pinned for reproducible benchmark runs: explicit arguments win,
    otherwise ROUGE_TEMPERATURE / ROUGE_SEED are honored when set. With no
    value at all the server keeps llama.cpp's default sampling.
    """
    if engine not in ("INT4", "INT8"):
        raise ValueError("engine must be INT4 or INT8")
    payload = {
        "request_id": request_id,
        "baseline_mode": baseline_mode or f"VRAM-gated:{purpose}",
        "prompt": prompt,
        "engine": engine,
        "system_prompt": system_prompt,
        "max_tokens": max_tokens,
    }
    effective_temperature = (
        temperature if temperature is not None else _env_float("ROUGE_TEMPERATURE")
    )
    effective_seed = seed if seed is not None else _env_int("ROUGE_SEED")
    if effective_temperature is not None:
        payload["temperature"] = effective_temperature
    if effective_seed is not None:
        payload["seed"] = effective_seed
    elif effective_temperature is not None and effective_temperature > 0:
        import random

        payload["seed"] = random.randint(1, 2**31 - 1)
    if min_tokens > 0:
        payload["min_tokens"] = min_tokens
    env_reset_cache = os.getenv("ROUGE_RESET_CACHE", "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    if reset_cache or env_reset_cache:
        payload["reset_cache"] = True
    _record_llm_call(purpose)
    resp = requests.post(f"{API_URL}/generate", json=payload, timeout=90)
    resp.raise_for_status()
    data = resp.json()
    input_tokens = int(data.get("input_tokens", 0))
    generated_tokens = int(data.get("generated_tokens", 0))
    _record_llm_tokens(input_tokens, generated_tokens, purpose)
    return GenerationResult(
        response=data["response"],
        input_tokens=input_tokens,
        generated_tokens=generated_tokens,
        max_tokens_used=int(data.get("max_tokens_used", max_tokens)),
        context_size=int(data.get("context_size", CONTEXT_SIZE)),
        timings=data.get("timings") or {},
    )


def generate_int8(
    prompt: str,
    *,
    request_id: str = "fallback_int8",
    system_prompt: str = "You are a helpful AI assistant. Answer concisely and solve the prompt fully.",
    max_tokens: int = 512,
    purpose: str = "execution",
    baseline_mode: Optional[str] = None,
    temperature: float | None = None,
    seed: int | None = None,
    min_tokens: int = 0,
    reset_cache: bool = False,
) -> GenerationResult:
    """
    Phase 2.5 Fallback: sends the full original prompt directly to the INT8 engine.
    """
    return generate(
        prompt,
        engine="INT8",
        request_id=request_id,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        purpose=purpose,
        baseline_mode=baseline_mode,
        temperature=temperature,
        seed=seed,
        min_tokens=min_tokens,
        reset_cache=reset_cache,
    )


def generate_int4(
    prompt: str,
    *,
    request_id: str = "simple_int4",
    system_prompt: str = "You are a helpful AI assistant. Answer concisely and solve the prompt fully.",
    max_tokens: int = 512,
    purpose: str = "execution",
    baseline_mode: Optional[str] = None,
    temperature: float | None = None,
    seed: int | None = None,
    min_tokens: int = 0,
    reset_cache: bool = False,
) -> GenerationResult:
    """Execute simple (low-entropy) work on the cheaper INT4 engine."""
    return generate(
        prompt,
        engine="INT4",
        request_id=request_id,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        purpose=purpose,
        baseline_mode=baseline_mode,
        temperature=temperature,
        seed=seed,
        min_tokens=min_tokens,
        reset_cache=reset_cache,
    )


def call_int8_engine(
    prompt: str,
    *,
    request_id: str = "fallback_int8",
    system_prompt: str = "You are a helpful AI assistant. Answer concisely and solve the prompt fully.",
    max_tokens: int = 512,
    purpose: str = "execution",
) -> str:
    """Backward-compatible text-only INT8 client."""
    return generate_int8(
        prompt,
        request_id=request_id,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        purpose=purpose,
    ).response


def count_int8_tokens(
    prompt: str,
    *,
    system_prompt: str,
    reserved_output_tokens: int,
    safety_margin_tokens: int = 128,
) -> TokenCountResult:
    payload = {
        "prompt": prompt,
        "engine": "INT8",
        "system_prompt": system_prompt,
        "reserved_output_tokens": reserved_output_tokens,
        "safety_margin_tokens": safety_margin_tokens,
    }
    resp = requests.post(f"{API_URL}/token-count", json=payload, timeout=15)
    resp.raise_for_status()
    return TokenCountResult(**resp.json())


# --------------------------------------------------------------------------- #
# Decomposition Tree Data Structure
# --------------------------------------------------------------------------- #

@dataclass
class DecompNode:
    node_id: str
    text: str
    intent_type: str
    token_length: int
    depth: int
    atomic: bool = False
    dependencies: List[str] = field(default_factory=list)
    children: List["DecompNode"] = field(default_factory=list)
    resolved_via: Optional[str] = None  # "decomposed" | "leaf" | "int8_fallback"
    response: Optional[str] = None
    generation: Optional[GenerationResult] = None
    failure_reason: Optional[str] = None
    # Clause-level task type from re-classification ("summarization" |
    # "extraction" | "code_generation" | "creative_writing" | "unknown" |
    # "mixed"). Drives engine routing: creative leaves need INT8 quality.
    task_type: str = "unknown"
    # Task type per clause, set when the node already carries the
    # segmentation-time classification (one entry per classified clause).
    # The DAG reuses these instead of re-running the embedding-based
    # classify() on texts that were already classified.
    clause_task_types: list[str] = field(default_factory=list)
    # Classifier entropy per clause. This preserves the conservative
    # high-entropy decision for a near-tie (margin < TIE_CUSHION) instead of
    # recomputing a low prior from the task type alone.
    clause_entropies: list[str] = field(default_factory=list)
    # Original instruction clauses and their attached payload. Keeping both
    # lets the parser path normalize paraphrased node text back to the clause
    # the classifier actually saw, and lets coverage validation prove no
    # distinct deliverable was dropped.
    clause_texts: list[str] = field(default_factory=list)
    clause_payloads: list[str] = field(default_factory=list)
    payload: str = ""
    payload_token_count: int = 0


MAX_RECURSION_DEPTH = 4
EST_VRAM_COST_PER_DECOMPOSE_MB = 350


def _fix_vram_cost_enabled() -> bool:
    raw = os.getenv("ROUGE_FIX_VRAM_COST")
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


def _is_dynamic_vram_mode() -> bool:
    dyn = (os.getenv("ROUGE_DYNAMIC_LOAD") or "").strip().lower() in {"1", "true", "yes", "on"}
    try:
        slots = int(os.getenv("ROUGE_PARALLEL_SLOTS", "1") or 1)
    except ValueError:
        slots = 1
    return dyn or slots > 1


def effective_vram_cost_per_decompose_mb() -> float:
    """Per-node VRAM growth estimate (0 when slots=1 preallocated under ROUGE_FIX_VRAM_COST)."""
    if not _fix_vram_cost_enabled():
        return float(EST_VRAM_COST_PER_DECOMPOSE_MB)
    return float(EST_VRAM_COST_PER_DECOMPOSE_MB) if _is_dynamic_vram_mode() else 0.0
# Total INT4 planning calls allowed per pipeline run. Advisory prompts make
# the small planner repeat the parent task at every level; without a global
# budget, recursion burns dozens of planning calls before the leaf limit
# rescues the run (measured: 12 fallback leaves, ~50s of planning).
MAX_PLANNING_ATTEMPTS = 4
# Consecutive planning failures (malformed graph, repeated parent, generic
# placeholders) before the circuit breaker routes nodes straight to leaves
# instead of burning an INT8 fallback call per node.
MAX_CONSECUTIVE_PLANNING_FAILURES = 2


def new_attempt_tracker(limit: int = MAX_PLANNING_ATTEMPTS) -> dict:
    """Mutable per-run planning budget shared across decompose() recursion."""
    return {
        "used": 0,
        "limit": limit,
        "fail_streak": 0,
        "capped": [],
        "breaker": [],
    }


def needs_further_decomposition(node: DagNode) -> bool:
    return not node.atomic and node.intent_type in {"complex", "mixed_intent"}


def _enabled(name: str, default_on: bool = True) -> bool:
    """Feature switch via environment (0/false/no/off disables)."""
    raw = os.getenv(name)
    if raw is None:
        return default_on
    return raw.strip().lower() not in {"0", "false", "no", "off"}


# The segmenter already decides where one imperative task ends. When every
# resulting clause opens with a task verb, the split is unambiguous and the
# INT4 parser adds nothing but latency. Relations are recovered from the
# connector that preceded each clause plus backward references.
MAX_DETERMINISTIC_CLAUSES = 4

# Only a connector immediately before a clause orders it; "then" in the
# middle of a clause is just prose.
_SEQUENTIAL_WINDOW = re.compile(
    r"\b(?:then|next|after\s+that)\b[\s,;:]*$", re.IGNORECASE
)
# A clause that points back at earlier output ("them", "the results",
# "what you found") needs those results, so it depends on every previous
# clause. Conservative: an extra edge costs one context block; a missing
# edge makes a leaf answer without its input.
_BACKREFERENCE = re.compile(
    r"\b(?:them|they|those|these|it|its|that|this|both|"
    r"the\s+(?:result|results|findings|output|previous|above|same)|"
    r"what\s+you\s+(?:found|have|learned))\b",
    re.IGNORECASE,
)


def deterministic_clause_plan(
    text: str,
) -> list[tuple[str, list[int]]] | None:
    """Build a clause DAG directly from the classifier's segmentation.

    Returns one ``(clause, dependency_indices)`` pair per imperative clause,
    where the indices point at earlier entries of the same plan. Returns None
    when the request is ambiguous (a clause is not an imperative, or there
    are more clauses than the executable-leaf budget) and the planner is
    still required.
    """
    clauses = [part for part in segment(text) if part.strip()]
    if not (2 <= len(clauses) <= MAX_DETERMINISTIC_CLAUSES):
        return None
    if not all(starts_with_task_verb(part) for part in clauses):
        return None

    plan: list[tuple[str, list[int]]] = []
    fix_seg = (os.getenv("ROUGE_FIX_SEGMENTATION") or "").strip().lower() in {"1", "true", "yes", "on"}
    search_text = split_payload(text)[0] if fix_seg else text
    cursor = 0
    for index, clause in enumerate(clauses):
        start = search_text.find(clause, cursor)
        if start < 0:
            # Segmentation changed the text (normalisation, masking): its
            # clauses are not a reliable plan, so let the planner decide.
            return None
        window = text[max(0, start - 24) : start]
        cursor = start + len(clause)
        if index == 0:
            dependencies: list[int] = []
        elif _BACKREFERENCE.search(clause):
            dependencies = list(range(index))
        elif _SEQUENTIAL_WINDOW.search(window):
            dependencies = [index - 1]
        else:
            dependencies = []
        plan.append((clause, dependencies))
    return plan


def deterministic_two_clause_plan(
    text: str,
) -> tuple[str, str, bool] | None:
    """Backward-compatible view of the two-clause case.

    Returns (first_task, second_task, sequential) or None when the request is
    not a clean two-clause imperative split.
    """
    plan = deterministic_clause_plan(text)
    if plan is None or len(plan) != 2:
        return None
    (first, first_deps), (second, second_deps) = plan
    if first_deps:
        return None
    return first.strip(" ,;."), second.strip(), bool(second_deps)


class DagCoverageError(ValueError):
    """A parsed DAG omitted (or mistyped) an instruction clause."""


_COVERAGE_TOKEN = re.compile(r"[a-z0-9_]+")
_COVERAGE_STOPWORDS = frozenset(
    {
        "the", "and", "with", "from", "that", "this", "these", "those",
        "then", "first", "second", "next", "also", "into", "over", "your",
        "you", "for", "are", "was", "were", "has", "have", "had", "its",
    }
)
_COVERAGE_MIN_SCORE = 0.15


def _content_tokens(text: str) -> set[str]:
    return {
        token
        for token in _COVERAGE_TOKEN.findall(text.lower())
        if len(token) > 2 and token not in _COVERAGE_STOPWORDS
    }


def _coverage_score(clause: str, node_text: str) -> float:
    clause_tokens = _content_tokens(clause)
    node_tokens = _content_tokens(node_text)
    if not clause_tokens or not node_tokens:
        return 0.0
    return len(clause_tokens & node_tokens) / min(
        len(clause_tokens), len(node_tokens)
    )


def _dominant_clause_type(classification) -> str:
    types = {clause.task_type for clause in classification.clauses}
    if len(types) == 1:
        return next(iter(types))
    return "mixed"


def _validate_clause_coverage(
    source_texts: list[str],
    source_types: list[str],
    nodes: list[DagNode],
    classifications: dict,
) -> dict[str, int]:
    """Map every original clause to one parsed node or raise coverage error.

    Matching is intentionally conservative: a node can cover a clause only
    when its re-classified task type agrees (unless the clause is unknown)
    and their content words overlap. A code-generation clause therefore
    cannot be covered by an extraction node that merely mentions error types.
    """
    if len(source_texts) < 2:
        # A single complex clause may legitimately be split into sub-tasks;
        # there is no independent deliverable to lose.
        return {}
    pairs: list[tuple[float, int, str]] = []
    for clause_index, clause_text in enumerate(source_texts):
        expected = (
            source_types[clause_index]
            if clause_index < len(source_types)
            else "unknown"
        )
        for node in nodes:
            actual = _dominant_clause_type(classifications[node.node_id])
            # Code is the one type where a lexical near-match is not enough:
            # an extraction node that mentions errors cannot replace a missing
            # script-writing deliverable. Other types only need a real lexical
            # match because short parser paraphrases are often mistyped.
            if expected == "code_generation" and actual != "code_generation":
                continue
            score = _coverage_score(clause_text, node.text)
            if score >= _COVERAGE_MIN_SCORE:
                pairs.append((score, clause_index, node.node_id))
    pairs.sort(reverse=True)
    mapped_nodes: set[str] = set()
    mapped_clauses: dict[int, str] = {}
    node_to_clause: dict[str, int] = {}
    for _score, clause_index, node_id in pairs:
        if clause_index in mapped_clauses or node_id in mapped_nodes:
            continue
        mapped_clauses[clause_index] = node_id
        mapped_nodes.add(node_id)
        node_to_clause[node_id] = clause_index
    missing = [
        index for index in range(len(source_texts)) if index not in mapped_clauses
    ]
    if missing:
        details = [
            f"#{index + 1} ({source_types[index] if index < len(source_types) else 'unknown'}): "
            f"{source_texts[index][:80]}"
            for index in missing
        ]
        raise DagCoverageError(
            "coverage validation failed; no matching DAG node for clause(s): "
            + "; ".join(details)
        )
    return node_to_clause


def _int8_fallback(
    result: "DecompNode",
    original_full_prompt: str,
    pipeline_id: str,
    failure: str,
) -> "DecompNode":
    result.resolved_via = "int8_fallback"
    result.failure_reason = failure
    logger.warning(
        "DAG validation failed for %s; using monolithic INT8 fallback: %s",
        result.node_id,
        failure,
    )
    print(
        f"[WARN] DAG validation failed for {result.node_id} ({failure}). "
        "Using monolithic INT8 fallback."
    )
    try:
        result.generation = generate_int8(
            original_full_prompt,
            request_id=f"{pipeline_id}:fallback:{result.node_id}",
            system_prompt=get_fallback_system_prompt(),
            max_tokens=FALLBACK_MAX_TOKENS,
            purpose="fallback",
        )
        result.response = result.generation.response
    except Exception as fallback_error:
        result.failure_reason = f"{failure}; INT8 fallback failed: {fallback_error}"
        logger.warning(
            "INT8 fallback failed for %s: %s", result.node_id, fallback_error
        )
    return result


def _clause_children(
    node: DagNode,
    plan: list[tuple[str, list[int]]],
    depth: int,
    original_full_prompt: str,
    pipeline_id: str,
    tracker: dict,
    inherited_dependencies: List[str],
    task_types: Optional[List[str]] = None,
    payloads: Optional[List[str]] = None,
    entropies: Optional[List[str]] = None,
) -> List["DecompNode"]:
    """Build the clause DAG without a planning call.

    Dependency indices in ``plan`` refer to earlier clauses of the same plan;
    they become edges between the generated children. When `task_types` is
    supplied (task type per split clause, in order), the clauses were already
    classified upstream during segmentation, so the embedding-based
    classify() pass is skipped and task types are reused.
    """
    children: List[DecompNode] = []
    child_ids = [f"{node.node_id}_n{index}" for index in range(len(plan))]
    for index, (clause_text, dependency_indices) in enumerate(plan):
        clause_tokens = estimate_tokens(clause_text)
        payload_i = (
            payloads[index]
            if payloads is not None and index < len(payloads)
            else ""
        )
        if task_types is not None and index < len(task_types):
            task_type_i = task_types[index]
            child_entropy = (
                entropies[index]
                if entropies is not None and index < len(entropies)
                else escalate(base_entropy_of(task_type_i), clause_tokens)
            )
            child_intent = "complex" if child_entropy == "high" else "simple"
        else:
            clause_classification = classify(
                clause_text,
                prompt_id=f"{pipeline_id}:{node.node_id}:clause{index}",
            )
            clause_types = [
                clause.task_type for clause in clause_classification.clauses
            ] or ["unknown"]
            task_type_i = (
                clause_types[0] if len(set(clause_types)) == 1 else "mixed"
            )
            child_intent = clause_classification.aggregate_label
            child_entropy = "low" if child_intent == "simple" else "high"
        child_id = child_ids[index]
        inherited = list(inherited_dependencies)
        inherited.extend(child_ids[i] for i in dependency_indices)
        child_node = DagNode(
            node_id=child_id,
            text=clause_text,
            intent_type=child_intent,
            token_length=clause_tokens,
            # The split is already unambiguous: each clause is answered
            # directly instead of asking the parser again.
            atomic=True,
            payload=payload_i,
            payload_token_count=estimate_tokens(payload_i) if payload_i else 0,
        )
        children.append(
            decompose(
                child_node,
                depth + 1,
                original_full_prompt,
                pipeline_id=pipeline_id,
                inherited_dependencies=list(dict.fromkeys(inherited)),
                task_type=task_type_i,
                attempt_tracker=tracker,
                clause_task_types=[task_type_i],
                clause_entropies=[child_entropy],
                clause_texts=[clause_text],
                clause_payloads=[payload_i],
            )
        )
    return children



def decompose(
    node: DagNode,
    depth: int,
    original_full_prompt: str,
    pipeline_id: str = "adhoc",
    inherited_dependencies: Optional[List[str]] = None,
    task_type: str = "unknown",
    attempt_tracker: dict | None = None,
    max_children: int = 0,
    clause_task_types: Optional[List[str]] = None,
    clause_entropies: Optional[List[str]] = None,
    clause_texts: Optional[List[str]] = None,
    clause_payloads: Optional[List[str]] = None,
) -> DecompNode:
    source_texts = list(clause_texts) if clause_texts is not None else []
    source_payloads = (
        list(clause_payloads)
        if clause_payloads is not None
        else [""] * len(source_texts)
    )
    result = DecompNode(
        node_id=node.node_id,
        text=node.text,
        intent_type=node.intent_type,
        token_length=node.token_length,
        depth=depth,
        atomic=node.atomic,
        dependencies=list(inherited_dependencies or []),
        task_type=task_type,
        clause_task_types=(
            list(clause_task_types) if clause_task_types is not None else [task_type]
        ),
        clause_entropies=(
            list(clause_entropies) if clause_entropies is not None else []
        ),
        clause_texts=source_texts,
        clause_payloads=source_payloads,
        payload=node.payload,
        payload_token_count=node.payload_token_count,
    )
    tracker = attempt_tracker if attempt_tracker is not None else new_attempt_tracker()

    if depth >= MAX_RECURSION_DEPTH:
        result.resolved_via = "leaf"
        return result

    if not needs_further_decomposition(node):
        result.resolved_via = "leaf"
        return result

    if not has_vram_headroom(effective_vram_cost_per_decompose_mb()):
        result.resolved_via = "leaf"
        return result

    # The classifier already knows the split; build that DAG directly instead
    # of paying for an INT4 parse call.
    if _enabled("ROUGE_DETERMINISTIC_DAG"):
        plan = deterministic_clause_plan(node.text)
        if plan is not None:
            # Task types per split clause come from the segmentation-time
            # classification (clause_task_types); skip re-classifying.
            task_types = (
                list(result.clause_task_types)
                if len(result.clause_task_types) >= len(plan)
                else None
            )
            payloads = (
                list(result.clause_payloads)
                if len(result.clause_payloads) >= len(plan)
                else None
            )
            entropies = (
                list(result.clause_entropies)
                if len(result.clause_entropies) >= len(plan)
                else None
            )
            try:
                result.children = _clause_children(
                    node,
                    plan,
                    depth,
                    original_full_prompt,
                    pipeline_id,
                    tracker,
                    result.dependencies,
                    task_types=task_types,
                    payloads=payloads,
                    entropies=entropies,
                )
            except Exception as exc:
                result.children = []
                print(
                    f"[WARN] deterministic clause DAG failed ({exc}); "
                    "using the planner."
                )
            else:
                result.resolved_via = "decomposed"
                logger.info(
                    "deterministic DAG node=%s clauses=%d nodes=%s",
                    node.node_id,
                    len(plan),
                    [
                        {
                            "node_id": child.node_id,
                            "task_type": child.task_type,
                            "atomic": child.atomic,
                            "payload_tokens": child.payload_token_count,
                        }
                        for child in result.children
                    ],
                )
                return result

    if _fix_vram_cost_enabled() and len(result.clause_texts) > 4:
        return _int8_fallback(
            result,
            original_full_prompt,
            pipeline_id,
            "more than 4 clauses exceeds DagPayload max_length=4; skipping planner",
        )

    if tracker["used"] >= tracker["limit"]:
        tracker["capped"].append(node.node_id)
        result.resolved_via = "leaf"
        return result
    tracker["used"] += 1

    # Mixed-intent nodes ask the planner for at most MIXED_MAX_CHILDREN
    # essential sub-tasks to keep the leaf + synthesis footprint small.
    mixed_cap = MIXED_MAX_CHILDREN if (
        node.intent_type == "mixed_intent" or task_type == "mixed"
    ) else 0
    effective_max_children = max_children if max_children > 0 else mixed_cap

    def _validate_plan(raw_response: dict) -> ValidatedDag:
        plan = validate_dag_response(raw_response)
        parent_text = " ".join(node.text.lower().split())
        if any(" ".join(child.text.lower().split()) == parent_text for child in plan.nodes):
            raise ValueError("decomposition repeated the parent task")
        if any(
            marker in child.text.lower()
            for child in plan.nodes
            for marker in _GENERIC_TASK_MARKERS
        ):
            raise ValueError("decomposition produced generic placeholder task text")
        return plan

    try:
        raw_response = call_int4_engine(
            node.text,
            node.node_id,
            request_id=f"{pipeline_id}:decompose:{node.node_id}",
            max_children=effective_max_children,
        )
        validated: ValidatedDag = _validate_plan(raw_response)
        tracker["fail_streak"] = 0
    except Exception as first_error:
        # One bounded repair attempt: show the planner its error and ask for
        # corrected JSON only. Repair calls consume budget like any planning
        # call, so worst case stays at 2x the attempt budget.
        repair_ok = False
        failure = str(first_error)
        if tracker["used"] < tracker["limit"]:
            tracker["used"] += 1
            try:
                retry_response = call_int4_engine(
                    f"{node.text}\n\nYour previous output was invalid "
                    f"({first_error}). Respond with ONLY the corrected JSON object.",
                    node.node_id,
                    request_id=f"{pipeline_id}:repair:{node.node_id}",
                    max_children=effective_max_children,
                )
                validated = _validate_plan(retry_response)
                tracker["fail_streak"] = 0
                repair_ok = True
            except Exception as repair_error:
                failure = str(repair_error)
        else:
            failure = f"{failure} (repair skipped: planning budget exhausted)"
        if not repair_ok:
            tracker["fail_streak"] += 1
            if tracker["fail_streak"] >= MAX_CONSECUTIVE_PLANNING_FAILURES:
                # Circuit breaker: the planner is stuck (e.g. repeating the
                # parent task every level). Answer this node as a plain leaf
                # instead of burning another full INT8 fallback call.
                tracker["breaker"].append(node.node_id)
                result.resolved_via = "leaf"
                result.failure_reason = (
                    f"planning circuit breaker after {tracker['fail_streak']} "
                    f"consecutive failures: {failure}"
                )
                logger.warning(
                    "planning circuit breaker for %s after %d failures: %s",
                    node.node_id,
                    tracker["fail_streak"],
                    failure,
                )
                return result
            # Malformed JSON, cycles, duplicate nodes, or a failed repair:
            # answer the full original prompt monolithically. A partial DAG
            # must never silently drop a deliverable.
            return _int8_fallback(
                result, original_full_prompt, pipeline_id, failure
            )

    node_by_id = {n.node_id: n for n in validated.nodes}
    prefix = f"{node.node_id}_"
    incoming: dict[str, list[str]] = {child_id: [] for child_id in node_by_id}
    for edge in validated.edges:
        incoming[edge.to].append(f"{prefix}{edge.from_}")

    # Classify parsed nodes before executing anything: coverage validation
    # needs their types, and a dropped/mistyped deliverable must trigger the
    # monolithic fallback before any leaf call is spent.
    child_classifications = {
        child_id: classify(
            node_by_id[child_id].text,
            prompt_id=f"{pipeline_id}:{node.node_id}:{child_id}",
        )
        for child_id in validated.topo_order
    }
    try:
        coverage = _validate_clause_coverage(
            result.clause_texts,
            result.clause_task_types,
            validated.nodes,
            child_classifications,
        )
    except DagCoverageError as coverage_error:
        return _int8_fallback(
            result, original_full_prompt, pipeline_id, str(coverage_error)
        )
    logger.info(
        "DAG coverage validation passed node=%s clauses=%d mapped_nodes=%s",
        node.node_id,
        len(result.clause_texts),
        coverage,
    )

    fallback_payload = next(
        (payload for payload in result.clause_payloads if payload), ""
    )
    for child_id in validated.topo_order:
        child_node = node_by_id[child_id]
        child_classification = child_classifications[child_id]
        clause_index = coverage.get(child_id)
        if clause_index is not None:
            # The planner's text is a paraphrase. Restore the exact clause the
            # classifier typed so the instruction, task type, payload, and
            # engine routing all stay grounded in the user's request.
            original_text = result.clause_texts[clause_index]
            task_type_i = (
                result.clause_task_types[clause_index]
                if clause_index < len(result.clause_task_types)
                else "unknown"
            )
            payload_i = (
                result.clause_payloads[clause_index]
                if clause_index < len(result.clause_payloads)
                else fallback_payload
            )
            clause_tokens = estimate_tokens(original_text)
            if clause_index < len(result.clause_entropies):
                child_entropy = result.clause_entropies[clause_index]
            else:
                child_entropy = escalate(
                    base_entropy_of(task_type_i), clause_tokens
                )
            child_intent = "complex" if child_entropy == "high" else "simple"
            clause_types = [task_type_i]
            child_clause_entropies = [child_entropy]
            child_clause_texts = [original_text]
            child_clause_payloads = [payload_i]
            atomic = True
            child_node = child_node.model_copy(
                update={
                    "node_id": f"{node.node_id}_{child_node.node_id}",
                    "text": original_text,
                    "intent_type": child_intent,
                    "token_length": clause_tokens,
                    "atomic": atomic,
                    "payload": payload_i,
                    "payload_token_count": (
                        estimate_tokens(payload_i) if payload_i else 0
                    ),
                }
            )
        else:
            # Dominant clause task type for engine routing downstream. Mixed
            # multi-clause children route to INT8 (safe default).
            clause_types = [
                clause.task_type for clause in child_classification.clauses
            ] or ["unknown"]
            # Content artifacts are useful leaf outputs, not planning
            # containers. Small planners otherwise tend to split a short story
            # into redundant introduction/body/conclusion nodes and lose the
            # requested artifact.
            atomic = child_node.atomic or bool(
                _ATOMIC_ARTIFACT_TASK.search(child_node.text)
            )
            child_node = child_node.model_copy(
                update={
                    "node_id": f"{node.node_id}_{child_node.node_id}",
                    "intent_type": child_classification.aggregate_label,
                    "token_length": sum(
                        clause.token_count for clause in child_classification.clauses
                    ),
                    "atomic": atomic,
                    "payload": child_node.payload or fallback_payload,
                }
            )
            child_clause_entropies = [
                clause.base_entropy for clause in child_classification.clauses
            ]
            child_clause_texts = [
                clause.text for clause in child_classification.clauses
            ]
            child_clause_payloads = [
                clause.payload for clause in child_classification.clauses
            ]
        child_task_type = (
            clause_types[0] if len(set(clause_types)) == 1 else "mixed"
        )
        child_result = decompose(
            child_node,
            depth + 1,
            original_full_prompt,
            pipeline_id=pipeline_id,
            inherited_dependencies=list(
                dict.fromkeys([*result.dependencies, *incoming[child_id]])
            ),
            task_type=child_task_type,
            attempt_tracker=tracker,
            max_children=effective_max_children,
            clause_task_types=clause_types,
            clause_entropies=child_clause_entropies,
            clause_texts=child_clause_texts,
            clause_payloads=child_clause_payloads,
        )
        result.children.append(child_result)
        logger.info(
            "DAG node=%s task_type=%s intent=%s atomic=%s payload_tokens=%d",
            child_result.node_id,
            child_result.task_type,
            child_result.intent_type,
            child_result.atomic,
            child_result.payload_token_count,
        )

    result.resolved_via = "decomposed"
    return result


def print_tree(node: DecompNode, indent: int = 0):
    pad = "  " * indent
    print(f"{pad}- [{node.resolved_via}] ({node.intent_type}, {node.token_length}tok) {node.text[:60]}")
    for child in node.children:
        print_tree(child, indent + 1)

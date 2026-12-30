"""
decompose.py

Phase 3: Rule-based VRAM-Gated Decomposition.

The legacy INT4 LLM DAG planner (GBNF JSON parse / repair / circuit breaker)
has been removed in favor of deterministic rule-based DAG creation
(`deterministic_clause_plan` and `DAG/rule_plan_b.py`).

Wired up to the FastAPI server:
  - `generate_int4` / `generate_int8` -> outgoing HTTP calls to /generate
  - `call_int8_engine`                -> fallback HTTP call to /generate (INT8)
  - `get_free_vram_mb`                -> live query to /telemetry (PyNVML)
"""

from __future__ import annotations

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
from .dag_models import DagNode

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
# Engine HTTP Calls (Execution / Fallback)
# --------------------------------------------------------------------------- #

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

    # Rule-based deterministic clause DAG only (INT4 LLM DAG decider removed).
    if _enabled("ROUGE_DETERMINISTIC_DAG"):
        plan = deterministic_clause_plan(node.text)
        if plan is not None:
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
                logger.warning(
                    "deterministic clause DAG failed for %s (%s); answering directly as leaf.",
                    node.node_id,
                    exc,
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
            "more than 4 clauses exceeds DagPayload max_length=4; using monolithic fallback",
        )

    # No rule-based split matched: answer directly as a leaf (zero LLM planner calls).
    result.resolved_via = "leaf"
    return result


def print_tree(node: DecompNode, indent: int = 0):
    pad = "  " * indent
    print(f"{pad}- [{node.resolved_via}] ({node.intent_type}, {node.token_length}tok) {node.text[:60]}")
    for child in node.children:
        print_tree(child, indent + 1)

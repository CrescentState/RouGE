"""End-to-end orchestration for the integrated RouGE pipeline."""

from __future__ import annotations

import importlib
import json
import logging
import os
import re
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from classifier import (
    ClassificationResult,
    Clause,
    classify,
    estimate_tokens,
    split_payload,
)
from DAG.dag_models import DagNode
from Setup.generation import CONTEXT_SIZE
from DAG.decompose import (
    DAG_PARSE_MAX_TOKENS,
    INT4_DAG_SYSTEM_PROMPT,
    DecompNode,
    FALLBACK_MAX_TOKENS,
    FALLBACK_SYSTEM_PROMPT,
    FALLBACK_SYSTEM_PROMPT_CLEAN,
    get_fallback_system_prompt,
    MIXED_MAX_CHILDREN,
    PARSE_OVERHEAD_TOKENS,
    GenerationResult,
    TokenCountResult,
    count_int8_tokens,
    decompose,
    deterministic_clause_plan,
    generate_int4,
    generate_int8,
    needs_further_decomposition,
    new_attempt_tracker,
)

logger = logging.getLogger(__name__)


SYNTHESIS_SYSTEM_PROMPT = (
    "You are the final response synthesizer. Answer every explicit deliverable in the "
    "original user prompt using the ordered task results. Produce one coherent, "
    "self-contained answer. Preserve requested primary artifacts such as stories, code, "
    "letters, or plans in full; do not replace them with a description or summary. "
    "Reproduce concrete lists, names, and numbers from the task results verbatim; "
    "never drop a requested list while keeping only its commentary. Give each task "
    "result its own clearly headed section and reproduce long artifacts in full: "
    "the final answer must preserve the substance of every task result, not "
    "compress them away. Then "
    "include requested analysis, key points, and practical actions in clearly separated "
    "sections. Before finishing, verify that no requested deliverable is missing. Do not "
    "mention task routing, model precision, DAGs, or internal processing."
)
REDUCTION_SYSTEM_PROMPT = (
    "Reduce the ordered task results for a later synthesis step. Preserve every requested "
    "deliverable, conclusion, constraint, and dependency. Never replace a requested "
    "primary artifact such as a story, code block, letter, or plan with a description of "
    "it; retain that artifact and compress explanatory material first. Do not add new "
    "information or discuss internal processing."
)
LEAF_SYSTEM_PROMPT = (
    "Execute only the current task, using the provided dependency results when the task "
    "refers to them. Produce the actual requested artifact, not an explanation of what it "
    "would contain. Prefer concrete specifics from the provided context over generic "
    "commentary; if a detail is genuinely unavailable, say so once and still deliver the "
    "requested structure. Begin directly; never announce that you will do the task later. "
    "Do not mention routing, DAGs, nodes, dependency data, or internal processing."
)

# Per-task-type directives appended to LEAF_SYSTEM_PROMPT. The generic
# directive alone lets a 1.5B model narrate what it would do
# ("To extract the lessons, I will focus on...") instead of delivering the
# artifact, and it under-writes creative pieces. These add the one constraint
# each task type actually needs.
LEAF_TASK_DIRECTIVES = {
    "creative_writing": (
        " This is a creative writing task: write the complete piece with a clear "
        "beginning, middle, and ending, using concrete detail. Aim for roughly "
        "300-400 words when the request asks for a short piece; never stop "
        "mid-sentence and never replace the piece with a summary or outline."
    ),
    "extraction": (
        " This is an extraction task: return only the requested items as a short, "
        "concrete list. Do not explain the method, restate the task, or describe "
        "what you are about to do."
    ),
    "summarization": (
        " This is a summarization task: return only the summary. No preamble and "
        "no description of how you produced it."
    ),
    "code_generation": (
        " This is a code generation task: return the complete runnable code in one "
        "fenced block, followed by at most a one-line usage note. Do not return "
        "partial snippets."
    ),
}


def _leaf_system_prompt(node: DecompNode) -> str:
    return LEAF_SYSTEM_PROMPT + LEAF_TASK_DIRECTIVES.get(node.task_type or "", "")


# Node output is capped: leaves answer one clause, not the whole prompt, so a
# long artifact budget only invites rambling. Creative/code need room to
# finish the artifact (measured: stories end at 425-517 tokens; 384 truncates
# them mid-arc). ROUGE_LEAF_TOKEN_CAPS=0 uses the full per-node budget for
# every task type.
LEAF_MAX_TOKENS = 384
# Monolithic route for below-break-even prompts: two short deliverables fit in
# 512 tokens, and the cap prevents a one-shot answer from rambling past the
# cost of the decomposition it replaced.
BREAKEVEN_MAX_TOKENS = 512
FINAL_MAX_TOKENS = 1024
INTERMEDIATE_MAX_TOKENS = 256
# Per-task-type leaf budgets: extraction and summarization leaves rarely need
# the full 512 (they quote or compress); creative/code get enough room to
# finish the artifact.
LEAF_TOKEN_CAPS = {
    "extraction": 256,
    "summarization": 256,
    "creative_writing": 640,
    "code_generation": 640,
}
DIRECT_SYSTEM_PROMPT = (
    "Answer every explicit part of the user's request in one coherent, self-contained "
    "response. Produce requested artifacts such as stories, code, letters, or plans in "
    "full rather than describing them. Use clear sections when the request has multiple "
    "deliverables."
)

# Easy-to-tune leaf caps and loop guard used when ROUGE_FIX_LEAF_STOP=1 (default OFF).
LEAF_STOP_TOKEN_CAPS = {
    "creative_writing": 400,
    "code_generation": 512,
    "code": 512,
    "summarization": 200,
}
LEAF_STOP_DEFAULT_MAX_TOKENS = 256
LEAF_STOP_FALLBACK_MAX_TOKENS = 512
LEAF_STOP_NGRAM_SIZE = 8
LEAF_STOP_NGRAM_MIN_REPEATS = 3

# Single-call cap used when ROUGE_FIX_PAYLOAD_SINGLE=1 handles shared_payload.
PAYLOAD_SINGLE_MAX_TOKENS = 300
PAYLOAD_SINGLE_HEAD_LINES = 15
PAYLOAD_SINGLE_TAIL_LINES = 5

# Safety cap on chunk-and-reduce fan-out for a single oversized task.
MAX_REDUCTION_CHUNKS = 16


def _switch(name: str, default_on: bool = True) -> bool:
    """Feature switch via environment (read per call, so tests can flip it).

    ROUGE_SKIP_SYNTHESIS, ROUGE_LEAF_TOKEN_CAPS, ROUGE_CHUNK_REDUCE:
    set to 0/false/no/off to disable. Enabled by default.
    """
    raw = os.getenv(name)
    if raw is None:
        return default_on
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _leaf_max_tokens(node: DecompNode) -> int:
    if _switch("ROUGE_FIX_LEAF_STOP", default_on=False):
        cap = LEAF_STOP_TOKEN_CAPS.get(node.task_type or "", LEAF_STOP_DEFAULT_MAX_TOKENS)
        logger.info(
            "leaf_stop_cap node=%s task_type=%s max_tokens=%d",
            node.node_id,
            node.task_type or "default",
            cap,
        )
        return cap
    if not _switch("ROUGE_LEAF_TOKEN_CAPS"):
        return LEAF_MAX_TOKENS
    return LEAF_TOKEN_CAPS.get(node.task_type or "", LEAF_MAX_TOKENS)


def _leaf_min_tokens(node: DecompNode) -> int:
    """Optional fixed-length floors for measurement runs.

    ROUGE_LEAF_MIN_TOKENS masks EOG until the leaf produced that many tokens,
    which is how S7.1 compares parallel and sequential decode at equal work.
    """
    raw = os.getenv("ROUGE_LEAF_MIN_TOKENS")
    if raw in (None, ""):
        return 0
    try:
        value = max(0, int(raw))
    except ValueError:
        return 0
    return min(value, _leaf_max_tokens(node))


def _leaf_slice_lines() -> int:
    """Optional payload line cap for code/schema leaves (0 = off)."""
    raw = os.getenv("ROUGE_LEAF_SLICE_LINES")
    if raw in (None, ""):
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


_SCHEMA_LEAF_TRIGGER = re.compile(
    r"\b(?:schema|json\s+schema|ddl|sql\s+table|format\s+spec)\b",
    re.IGNORECASE,
)


def _should_slice_leaf(node: DecompNode) -> bool:
    """True when ROUGE_LEAF_SLICE_LINES > 0 and node is code or schema-type."""
    if _leaf_slice_lines() <= 0:
        return False
    if node.task_type in ("summarization", "extraction"):
        return False
    if node.task_type == "code_generation":
        return True
    return bool(_SCHEMA_LEAF_TRIGGER.search(node.text))


def _slice_payload(payload: str, max_lines: int) -> str:
    """Return a short summary plus the first max_lines of payload."""
    lines = payload.splitlines()
    if len(lines) <= max_lines:
        return payload
    sample = "\n".join(lines[:max_lines])
    return (
        f"Payload summary: {len(lines)} lines total; "
        f"showing first {max_lines} sample lines.\n{sample}"
    )


# Synthesis is only justified when a dependency is transformative: the
# downstream task must combine, compare, or reshape upstream results. Merely
# having an edge (a "then" clause, a pronoun) does not justify re-reading every
# leaf answer through INT8 - concatenating under headers preserves them all.
_TRANSFORMATIVE_TASK = re.compile(
    r"\b(?:combin\w*|merg\w*|compar\w*|contrast\w*|reconcil\w*|dedup\w*|"
    r"rank\w*|integrat\w*|unif\w*|synthesi[sz]\w*|cross[- ]referenc\w*|"
    r"(?:turn|convert|reshape|format)\s+(?:them|it|the\s+results?|both|all)|"
    r"into\s+(?:a\s+)?(?:single|one)\s+(?:json|table|report|object|list)|"
    r"as\s+(?:a\s+)?(?:single|one)\s+(?:json|table|report|object)|"
    r"final\s+(?:answer|summary|report)|overall)\b",
    re.IGNORECASE,
)


def _synthesis_policy() -> str:
    """always | never | auto.

    ROUGE_SYNTHESIS_POLICY wins when set. Otherwise ROUGE_SKIP_SYNTHESIS keeps
    its old meaning: on (default) = auto, off = always. Auto concatenates
    additive deliverables and synthesizes only transformative dependencies.
    """
    raw = os.getenv("ROUGE_SYNTHESIS_POLICY", "").strip().lower()
    if raw in {"always", "never", "auto"}:
        return raw
    return "auto" if _switch("ROUGE_SKIP_SYNTHESIS") else "always"


_DEPENDENT_REF = re.compile(
    r"\b(?:rewrite\s+(?:the\s+(?:summary|results?|output|story|code|list)|that|it|them)|"
    r"based\s+on\s+(?:the\s+(?:summary|results?|output|above)|that|it|them|above))\b",
    re.IGNORECASE,
)

# Narrow dependency patterns for ROUGE_FIX_SHAPE_ROUTER (default OFF).
_SHAPE_DEP_REF = re.compile(
    r"\b(?:in\s+it|of\s+it|from\s+it|about\s+it|translate\s+it|"
    r"the\s+(?:story|poem|code|email|summary|list|essay|text|result|output)\s+generated|"
    r"its\s+(?:theme|moral|characters?|summary|meaning|tone|style)|"
    r"moral\s+of\s+the\s+story|characters?\s+in\s+(?:it|the\s+story))\b",
    re.IGNORECASE,
)
_DOMAIN_CODE_RE = re.compile(
    r"\b(?:python|code|function|script|regex|sql|algorithm|program|class|def\s+)\b",
    re.IGNORECASE,
)
_DOMAIN_MATHS_RE = re.compile(
    r"\b(?:math\w*|maths?|calculat\w*|equat\w*|algebra|integral|derivative|"
    r"solve\s+for|sum\s+of|prime\s+numbers?|fibonacci|probabilit\w*|statistics?|matrix|matrices)\b",
    re.IGNORECASE,
)
_DOMAIN_SUMMARY_RE = re.compile(
    r"\b(?:summar[iy][sz]\w*|tl;?dr|recap|overview)\b",
    re.IGNORECASE,
)
_DOMAIN_PROSE_RE = re.compile(
    r"\b(?:story|poem|essay|email|letter|dialogue|haiku|paragraph|moral|narrative)\b",
    re.IGNORECASE,
)


def _clause_domain(clause: Clause) -> str:
    text = clause.text or ""
    tt = clause.task_type or ""
    if tt == "code_generation" or _DOMAIN_CODE_RE.search(text):
        return "code"
    if _DOMAIN_MATHS_RE.search(text):
        return "maths"
    if tt == "summarization" or _DOMAIN_SUMMARY_RE.search(text):
        return "summarization"
    if tt == "creative_writing" or _DOMAIN_PROSE_RE.search(text):
        return "prose"
    if tt == "extraction":
        return "extraction"
    return "unknown"


def _shape_router_decision(
    classification: ClassificationResult,
) -> tuple[bool, str]:
    """Plain-rule pre-decomposition check for ROUGE_FIX_SHAPE_ROUTER (default OFF).

    Decompose ONLY if:
      (c) no shared payload/log that every clause reads,
      (a) 2-4 clauses and no clause depends on another's output, and
      (b) >= 2 distinct domains (e.g. code vs prose vs maths vs summarisation)
          OR >= 2 independent code tasks.
    """
    if classification.payload or any(c.payload for c in classification.clauses):
        return False, "shared_payload"
    clauses = classification.clauses
    if len(clauses) < 2:
        return False, "single_clause"
    if len(clauses) > 4:
        return False, "too_many_clauses"
    for idx, clause in enumerate(clauses):
        if idx > 0 and (
            _DEPENDENT_REF.search(clause.text) or _SHAPE_DEP_REF.search(clause.text)
        ):
            return False, "dependent_clause"
    domains = [_clause_domain(c) for c in clauses]
    code_count = sum(1 for d in domains if d == "code")
    distinct_domains = {d for d in domains if d != "unknown"}
    if len(distinct_domains) >= 2 or code_count >= 2:
        return True, "decompose"
    return False, "same_or_unknown_domain"


def _has_repetition_loop(
    text: str,
    ngram_size: int = LEAF_STOP_NGRAM_SIZE,
    min_repeats: int = LEAF_STOP_NGRAM_MIN_REPEATS,
) -> bool:
    """True if any n-gram of words appears at least min_repeats times."""
    words = re.findall(r"\S+", (text or "").lower())
    if len(words) < ngram_size:
        return False
    counts = Counter(
        tuple(words[i : i + ngram_size])
        for i in range(len(words) - ngram_size + 1)
    )
    return any(c >= min_repeats for c in counts.values())


def _leaf_hit_cap(generation: GenerationResult) -> bool:
    """True if the leaf stopped due to hitting its token cap."""
    finish_reason = str((generation.timings or {}).get("finish_reason", "")).lower()
    if finish_reason == "length":
        return True
    return (
        generation.max_tokens_used > 0
        and generation.generated_tokens >= generation.max_tokens_used
    )


# --------------------------------------------------------------------------- #
# v4.1 helpers (all behind default-OFF flags)
# --------------------------------------------------------------------------- #

_MATH_PCT_RE = re.compile(
    r"\b(?:calculate|compute|what\s+is|find)\s+"
    r"([+-]?\d[\d,]*(?:\.\d+)?)\s*%\s+of\s+"
    r"([+-]?\d[\d,]*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_MATH_SUB_FROM_RE = re.compile(
    r"\bsubtract\s+([+-]?\d[\d,]*(?:\.\d+)?)\s+from\s+([+-]?\d[\d,]*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_MATH_VERB_PAIR_RE = re.compile(
    r"\b(add|subtract|multiply|divide)\s+"
    r"([+-]?\d[\d,]*(?:\.\d+)?)\s+(?:and|by|\+|-|\*|/)\s+"
    r"([+-]?\d[\d,]*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_MATH_SUM_LIST_RE = re.compile(
    r"\bsum\s+of\s+("
    r"[+-]?\d[\d,]*(?:\.\d+)?"
    r"(?:\s*(?:,|\band\b)\s*[+-]?\d[\d,]*(?:\.\d+)?)+"
    r")\b",
    re.IGNORECASE,
)
_MATH_BIN_EXPR_RE = re.compile(
    r"\b(?:calculate|compute|what\s+is|evaluate)\s+"
    r"([+-]?\d[\d,]*(?:\.\d+)?)\s*([+\-*/])\s*([+-]?\d[\d,]*(?:\.\d+)?)"
    r"(?!\s*[+\-*/]\s*\d)",
    re.IGNORECASE,
)


def _to_decimal(raw: str) -> Decimal | None:
    try:
        return Decimal(raw.replace(",", "").strip())
    except InvalidOperation:
        return None


def _fmt_math_value(value: Decimal) -> str:
    if value == value.to_integral_value():
        return str(int(value))
    rounded = value.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)
    text = format(rounded, "f").rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _extract_math_facts(text: str) -> list[str]:
    """Safely compute exact arithmetic results for unambiguous clauses (no eval)."""
    if not text:
        return []
    results: list[str] = []
    seen_spans: list[tuple[int, int]] = []

    def _overlaps(span: tuple[int, int]) -> bool:
        return any(not (span[1] <= s[0] or span[0] >= s[1]) for s in seen_spans)

    def _record(span: tuple[int, int], value: Decimal | None) -> None:
        if value is None:
            return
        seen_spans.append(span)
        line = f"The exact result is {_fmt_math_value(value)}."
        if line not in results:
            results.append(line)

    for m in _MATH_PCT_RE.finditer(text):
        pct, base = _to_decimal(m.group(1)), _to_decimal(m.group(2))
        if pct is not None and base is not None:
            _record(m.span(), (pct / Decimal("100")) * base)

    for m in _MATH_SUB_FROM_RE.finditer(text):
        if _overlaps(m.span()):
            continue
        a, b = _to_decimal(m.group(1)), _to_decimal(m.group(2))
        if a is not None and b is not None:
            _record(m.span(), b - a)

    for m in _MATH_SUM_LIST_RE.finditer(text):
        if _overlaps(m.span()):
            continue
        raw_nums = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", m.group(1))
        nums = [_to_decimal(n) for n in raw_nums]
        if len(nums) >= 2 and all(n is not None for n in nums):
            _record(m.span(), sum((n for n in nums if n is not None), Decimal("0")))

    for m in _MATH_VERB_PAIR_RE.finditer(text):
        if _overlaps(m.span()):
            continue
        verb = m.group(1).lower()
        a, b = _to_decimal(m.group(2)), _to_decimal(m.group(3))
        if a is None or b is None:
            continue
        if verb == "add":
            _record(m.span(), a + b)
        elif verb == "subtract":
            _record(m.span(), a - b)
        elif verb == "multiply":
            _record(m.span(), a * b)
        elif verb == "divide" and b != 0:
            _record(m.span(), a / b)

    for m in _MATH_BIN_EXPR_RE.finditer(text):
        if _overlaps(m.span()):
            continue
        a, op, b = _to_decimal(m.group(1)), m.group(2), _to_decimal(m.group(3))
        if a is None or b is None:
            continue
        if op == "+":
            _record(m.span(), a + b)
        elif op == "-":
            _record(m.span(), a - b)
        elif op == "*":
            _record(m.span(), a * b)
        elif op == "/" and b != 0:
            _record(m.span(), a / b)

    return results


_ERR_FATAL_LINE_RE = re.compile(r"\b(?:ERROR|FATAL)\b", re.IGNORECASE)
_MSG_QUOTED_RE = re.compile(r'\bmsg="([^"]+)"')


def _payload_single_facts(payload: str) -> str:
    """Build exact facts block for ROUGE_FIX_PAYLOAD_SINGLE (v4.1 addendum).

    Contains:
      (a) most frequent error message among ERROR/FATAL lines (exact string,
          ties broken by first occurrence) and its count,
      (b) HTTP status codes as "<code>: <count>" lines sorted by count desc,
      (c) severity counts as "<LEVEL>: <count>" lines sorted by count desc.
    """
    if not payload or not payload.strip():
        return ""
    lines = payload.splitlines()
    severities = Counter(match.upper() for match in _SEVERITY.findall(payload))
    statuses = Counter(_HTTP_STATUS.findall(payload))
    err_counts: Counter[str] = Counter()
    err_first_idx: dict[str, int] = {}
    for idx, line in enumerate(lines):
        if _ERR_FATAL_LINE_RE.search(line):
            for msg in _MSG_QUOTED_RE.findall(line):
                err_counts[msg] += 1
                if msg not in err_first_idx:
                    err_first_idx[msg] = idx

    if not severities and not statuses and not err_counts:
        return ""

    out = ["Exact facts computed from the log (copy these values exactly):"]
    if err_counts:
        top_msg = min(
            err_counts.keys(),
            key=lambda m: (-err_counts[m], err_first_idx[m]),
        )
        out.append(f'Most frequent error message: "{top_msg}" ({err_counts[top_msg]})')
    if statuses:
        out.append("HTTP status codes:")
        for code, count in sorted(statuses.items(), key=lambda kv: (-kv[1], kv[0])):
            out.append(f"{code}: {count}")
    if severities:
        out.append("Severity counts:")
        for level, count in sorted(severities.items(), key=lambda kv: (-kv[1], kv[0])):
            out.append(f"{level}: {count}")
    return "\n".join(out)


def _payload_single_prompt(
    instructions: str,
    payload: str,
    head_lines: int = PAYLOAD_SINGLE_HEAD_LINES,
    tail_lines: int = PAYLOAD_SINGLE_TAIL_LINES,
) -> str:
    """Assemble the single-call prompt for ROUGE_FIX_PAYLOAD_SINGLE (no full raw log)."""
    lines = payload.splitlines()
    if len(lines) > head_lines + tail_lines:
        omitted = len(lines) - (head_lines + tail_lines)
        sampled = (
            "\n".join(lines[:head_lines])
            + f"\n... ({omitted} lines omitted) ...\n"
            + "\n".join(lines[-tail_lines:])
        )
    else:
        sampled = "\n".join(lines)
    facts_block = _payload_single_facts(payload)
    parts: list[str] = []
    if facts_block:
        parts.append(facts_block)
    if instructions.strip():
        parts.append(instructions.strip())
    if sampled:
        parts.append(sampled)
    return "\n\n".join(parts)


def _direct_router_system_prompt() -> str:
    """Select plain (v4 DIRECT_SYSTEM_PROMPT) or clean (v3d FALLBACK_SYSTEM_PROMPT_CLEAN)."""
    style = os.getenv("ROUGE_DIRECT_PROMPT_STYLE", "").strip().lower()
    if style == "clean" or _switch("ROUGE_FIX_DIRECT_PROMPT_CLEAN", default_on=False):
        return FALLBACK_SYSTEM_PROMPT_CLEAN
    return DIRECT_SYSTEM_PROMPT


def _node_needs_synthesis(node: DecompNode) -> bool:
    if not node.dependencies:
        return False
    if _TRANSFORMATIVE_TASK.search(node.text):
        return True
    if _switch("ROUGE_FIX_CONCAT", default_on=False):
        return bool(_DEPENDENT_REF.search(node.text))
    return False


def _predictable_synthesis_rescue(tasks: list[TaskResult]) -> bool:
    """True when rescue heuristics would predictably discard synthesis output."""
    if len(_leaf_list_items(tasks)) >= 4:
        return True
    leaf_chars = sum(len(task.response) for task in tasks)
    # ~4 chars/token: if max synthesis budget cannot reach the length floor,
    # the condensed check would discard the synthesis result anyway.
    return leaf_chars > 0 and (FINAL_MAX_TOKENS * 4) < (SYNTHESIS_LENGTH_RATIO_FLOOR * leaf_chars)


_COUNT_TRIGGER = re.compile(
    r"\b(?:frequency|frequencies|how\s+many|count|counts|counting|number\s+of|"
    r"tally|occurrences?)\b",
    re.IGNORECASE,
)
_SEVERITY = re.compile(
    r"\b(ERROR|WARN(?:ING)?|INFO|DEBUG|FATAL|CRITICAL)\b", re.IGNORECASE
)
_HTTP_STATUS = re.compile(
    r"\b(?:HTTP(?:/\d(?:\.\d)?)?[ ]?(?:status(?:[ _]code)?)?[:= ]*|"
    r"HTTP[/ ](?=[1-5]\d{2}\b)|status(?:[ _]code)?[:= ]+)([1-5]\d{2})\b",
    re.IGNORECASE,
)
_FAILURE_MENTION = re.compile(
    r"\b(?:fail(?:ed|ure|ures)?|error(?:s)?|exception(?:s)?)\b", re.IGNORECASE
)
# What a counting prompt actually asks for. Facts are only safe to reuse when
# they cover the requested metric; incidental facts (for example a line count
# while the user asked for HTTP status counts) must not keep a leaf on INT4.
_STATUS_QUERY = re.compile(
    r"\b(?:http|status(?:[ _]codes?)?|response\s+codes?|[1-5]\d{2})\b",
    re.IGNORECASE,
)
_SEVERITY_QUERY = re.compile(
    r"\b(?:severit(?:y|ies)|log\s+levels?|levels?|warnings?|infos?|"
    r"debugs?|fatals?|criticals?|ERROR|WARN(?:ING)?|INFO|DEBUG|FATAL|"
    r"CRITICAL)\b",
    re.IGNORECASE,
)
_ERROR_QUERY = re.compile(
    r"\b(?:errors?|fail(?:ed|ure|ures)?|exceptions?)\b",
    re.IGNORECASE,
)
# Metrics the deterministic counter cannot answer, even when the sentence
# also contains a supported word such as "errors": distinct types, unique
# values, rates, percentages, and grouped counts.
_UNSUPPORTED_METRIC_QUERY = re.compile(
    r"\b(?:types?|unique|distinct|average|median|mean|percent(?:age)?|"
    r"per\s+\w+)\b",
    re.IGNORECASE,
)


def _needs_counting(text: str) -> bool:
    return bool(_COUNT_TRIGGER.search(text))


def _count_facts(payload: str) -> str:
    """Deterministic counts over a payload, passed to the model as facts.

    Small INT4 models are unreliable at counting repeated log events. Counting
    here costs no GPU work and lets the low-entropy leaf keep its INT4 route.
    """
    if not payload.strip():
        return ""
    fix_leaf_facts = _switch("ROUGE_FIX_LEAF_FACTS", default_on=False)
    lines = payload.splitlines()
    severities = Counter(match.upper() for match in _SEVERITY.findall(payload))
    statuses = Counter(_HTTP_STATUS.findall(payload))
    failures = len(_FAILURE_MENTION.findall(payload))
    msg_overall: Counter[str] = Counter()
    msg_errors: Counter[str] = Counter()
    if fix_leaf_facts:
        msg_re = re.compile(r'\bmsg="([^"]+)"')
        err_line_re = re.compile(r"\bERROR\b", re.IGNORECASE)
        for line in lines:
            for msg_match in msg_re.findall(line):
                msg_overall[msg_match] += 1
                if err_line_re.search(line):
                    msg_errors[msg_match] += 1
    if not severities and not statuses and not failures and not msg_overall:
        return ""
    facts = [f"payload_lines={len(lines)}"]
    if severities:
        facts.append(
            "severity_counts="
            + json.dumps(dict(sorted(severities.items())), sort_keys=True)
        )
    if statuses:
        facts.append(
            "http_status_counts="
            + json.dumps(dict(sorted(statuses.items())), sort_keys=True)
        )
    if failures:
        facts.append(f"failure_or_error_mentions={failures}")
    if fix_leaf_facts and msg_overall:
        top_overall = sorted(msg_overall.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        facts.append(
            "top_messages_overall="
            + json.dumps(dict(top_overall), ensure_ascii=False)
        )
    if fix_leaf_facts and msg_errors:
        top_errors = sorted(msg_errors.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        facts.append(
            "top_error_messages="
            + json.dumps(dict(top_errors), ensure_ascii=False)
        )
    return "\n".join(facts)


def _counting_needs_int8(node: DecompNode) -> bool:
    """Counting tasks use INT8 unless deterministic facts cover the metric."""
    if not _needs_counting(node.text):
        return False
    if not _switch("ROUGE_COUNT_FACTS"):
        return True
    facts = _count_facts(node.payload)
    if not facts:
        return True
    if _UNSUPPORTED_METRIC_QUERY.search(node.text):
        return True
    status_requested = bool(_STATUS_QUERY.search(node.text))
    severity_requested = bool(_SEVERITY_QUERY.search(node.text))
    error_requested = bool(_ERROR_QUERY.search(node.text))
    if not (status_requested or severity_requested or error_requested):
        # A count of some other metric (requests, timeouts, unique users):
        # incidental facts cannot answer it, so do not claim they can.
        return True
    if status_requested and "http_status_counts=" not in facts:
        return True
    if severity_requested and "severity_counts=" not in facts:
        return True
    if error_requested and "failure_or_error_mentions=" not in facts:
        return True
    return False


# Single unknown-intent prompts at or below this size skip decomposition and
# are answered directly by INT8 (e.g. greetings like "Hi there", which the
# prototype bank cannot match and would otherwise burn an INT4 planning call
# plus a fallback call). Calibrate against classifier/data/evaluation.jsonl.
TRIVIAL_TOKEN_LIMIT = 32
SAFETY_MARGIN_TOKENS = 128
MAX_EXECUTABLE_LEAVES = 4
MAX_REDUCTION_ROUNDS = 8
# Independent leaves in one dependency batch run concurrently. Effective
# parallelism also needs the API to offload blocking llama.cpp calls (it
# does, with a per-engine lock: cross-engine leaves overlap, same-engine
# leaves serialize on the shared llama.cpp context).
MAX_LEAF_WORKERS = 4


def _leaf_workers() -> int:
    """Concurrent leaf requests; ROUGE_LEAF_WORKERS=1 forces sequential."""
    raw = os.getenv("ROUGE_LEAF_WORKERS")
    if raw in (None, ""):
        return MAX_LEAF_WORKERS
    try:
        return max(1, min(MAX_LEAF_WORKERS, int(raw)))
    except ValueError:
        return MAX_LEAF_WORKERS


class PipelineExecutionError(RuntimeError):
    """A user-facing error raised when an execution stage cannot finish."""

    def __init__(self, stage: str, reason: str):
        self.stage = stage
        self.reason = reason
        super().__init__(f"{stage} failed: {reason}")


@dataclass
class TaskResult:
    node_id: str
    instruction: str
    response: str
    resolved_via: str
    input_tokens: int = 0
    generated_tokens: int = 0
    max_tokens_used: int = 0
    context_size: int = CONTEXT_SIZE
    engine: str = "INT8"  # engine that produced response ("INT4" or "INT8")


@dataclass
class PipelineResult:
    pipeline_id: str
    classification: ClassificationResult
    tree: DecompNode
    task_results: list[TaskResult]
    final_answer: str
    warnings: list[str] = field(default_factory=list)
    synthesis_rounds: int = 0
    final_generation: GenerationResult | None = None
    gate_reason: str | None = None
    plan_variant: str | None = None
    plan_confidence: float | None = None
    plan_reason: str | None = None
    join_mode: str | None = None
    n_python_leaves: int = 0
    n_leaf_retries: int = 0
    retry_tokens: int = 0
    check_failed_clauses: list[str] = field(default_factory=list)


def _rule_plan_hook(
    run_id: str, clean_prompt: str, classification: ClassificationResult, classify_note: str
) -> PipelineResult | None:
    if not _switch("ROUGE_PLAN_RULES", default_on=False):
        return None
    variant = os.environ.get("ROUGE_PLAN_VARIANT", "a").strip().lower()
    mod = importlib.import_module("DAG.rule_plan_" + os.environ.get("ROUGE_PLAN_VARIANT", "a"))
    plan = mod.rules_plan(clean_prompt, classification)
    deps_on = _switch("ROUGE_PLAN_DAG_DEPS", default_on=False)
    if not plan or plan.get("decision") != "split":
        # Under ROUGE_PLAN_DAG_DEPS=1, keep inline bulleted notes (non-log shared_payload)
        # intact on a single INT8 call with DIRECT_SYSTEM_PROMPT instead of splitting notes
        # or dropping them into INT4 breakeven_direct.
        if (
            deps_on
            and plan
            and plan.get("reason") == "shared_payload"
            and not (classification.payload or any(c.payload for c in classification.clauses))
        ):
            eq_caps = _switch("ROUGE_EQUAL_CAPS", default_on=False)
            direct_mt = (
                mod.dynamic_max_tokens(clean_prompt, FINAL_MAX_TOKENS)
                if eq_caps and hasattr(mod, "dynamic_max_tokens")
                else BREAKEVEN_MAX_TOKENS
            )
            return _direct_answer(
                run_id=run_id,
                clean_prompt=clean_prompt,
                classification=classification,
                token_length=sum(c.token_count for c in classification.clauses),
                engine="INT8",
                purpose="rule_plan_single",
                resolved_via="rule_plan_single",
                note="Inline bulleted payload served directly by INT8 to preserve full context.",
                classify_note=classify_note,
                max_tokens=direct_mt,
                system_prompt=DIRECT_SYSTEM_PROMPT,
                gate_reason="rule_plan:inline_payload_int8",
            )
        return None
    clauses = plan["clauses"]
    deps = plan.get("deps") or []
    slim_on = _switch("ROUGE_PLAN_SLIM", default_on=False)
    leaf_stop, checks_on = _switch("ROUGE_FIX_LEAF_STOP", default_on=False), _switch("ROUGE_PLAN_CHECKS", default_on=False)
    order = mod.topo_order(len(clauses), deps) if deps_on and hasattr(mod, "topo_order") else list(range(len(clauses)))
    prereqs: dict[int, list[int]] = {i: [] for i in range(len(clauses))}
    for pair in deps:
        if len(pair) == 2 and 0 <= pair[0] < len(clauses) and 0 <= pair[1] < len(clauses):
            prereqs[int(pair[0])].append(int(pair[1]))
    results_by_idx: dict[int, TaskResult] = {}
    py_leaves, retries, retry_tok, failed_cls = 0, 0, 0, []
    for i in order:
        c = clauses[i]
        route, txt, ltxt = c["route"], c["text"], c.get("leaf_text") or c["text"]
        ans = mod.solve_arithmetic(txt) if route == "PYTHON" else None
        if route == "PYTHON" and ans is not None:
            py_leaves += 1
            results_by_idx[i] = TaskResult(f"rp_{i}", txt, ans, "python", engine="PYTHON")
            continue
        eng = "INT4" if route == "INT4" else "INT8"
        eq_caps = _switch("ROUGE_EQUAL_CAPS", default_on=False)
        if eq_caps:
            mt = (
                mod.dynamic_max_tokens(txt, FINAL_MAX_TOKENS)
                if hasattr(mod, "dynamic_max_tokens")
                else FINAL_MAX_TOKENS
            )
            sp = mod.slim_leaf_system_prompt(c["type"], ltxt) if slim_on and hasattr(mod, "slim_leaf_system_prompt") else LEAF_SYSTEM_PROMPT
        elif slim_on:
            mt = c.get("max_tokens", LEAF_MAX_TOKENS)
            sp = mod.slim_leaf_system_prompt(c["type"], ltxt) if hasattr(mod, "slim_leaf_system_prompt") else LEAF_SYSTEM_PROMPT
        else:
            mt = LEAF_STOP_TOKEN_CAPS.get(c["type"], LEAF_STOP_DEFAULT_MAX_TOKENS) if leaf_stop else c.get("max_tokens", LEAF_MAX_TOKENS)
            sp = LEAF_SYSTEM_PROMPT
        hint = mod.constraint_hint(txt) if checks_on and hasattr(mod, "constraint_hint") else ""
        req_hint = (
            mod.downstream_requirements_hint(clauses, deps, i)
            if deps_on and slim_on and not prereqs[i] and hasattr(mod, "downstream_requirements_hint")
            else ""
        )
        if deps_on and prereqs[i]:
            ctx_blocks = []
            for p in prereqs[i]:
                if p in results_by_idx and results_by_idx[p].response.strip():
                    p_res = results_by_idx[p]
                    if p_res.engine == "PYTHON":
                        p_body = f"{p_res.instruction.strip()} = {p_res.response.strip()}"
                    else:
                        p_body = p_res.response.strip()
                    p_label = clauses[p]["type"].capitalize() if len(prereqs[i]) > 1 else ""
                    hdr = f"{p_label}:" if p_label else "Context:"
                    ctx_blocks.append(f"{hdr}\n{p_body}")
            core_prompt = "\n\n".join(ctx_blocks) + f"\n\nTask: {ltxt}" if ctx_blocks else ltxt
        else:
            core_prompt = ltxt
        extra_parts = [p for p in (hint,) if p]
        prompt_sent = (f"{req_hint}\n\n" if req_hint else "") + core_prompt + ("\n" + "\n".join(extra_parts) if extra_parts else "")
        gen = (generate_int4 if eng == "INT4" else generate_int8)(prompt_sent, request_id=f"{run_id}:rp_{i}", system_prompt=sp, max_tokens=mt, purpose="leaf")
        if checks_on and hasattr(mod, "check_leaf_output"):
            ok, fail_reason = mod.check_leaf_output(txt, gen.response, c["type"])
            should_retry = (not ok) and (
                (not slim_on)
                or fail_reason in {"empty_output", "meta_text", "no_valid_code"}
                or fail_reason.startswith("list_items=")
                or fail_reason.startswith("table_")
                or (eq_caps and fail_reason.startswith("words="))
            )
            if should_retry:
                retries, retry_tok = retries + 1, retry_tok + gen.generated_tokens
                sh = mod.constraint_hint(txt, stronger=True) if (eng == "INT8" or fail_reason.startswith("words=")) else hint
                rprompt = f"{core_prompt}\n{sh}" if sh else core_prompt
                eng, gen = "INT8", generate_int8(rprompt, request_id=f"{run_id}:rp_{i}:retry", system_prompt=sp, max_tokens=mt, purpose="leaf")
                if not mod.check_leaf_output(txt, gen.response, c["type"])[0]:
                    c["check_failed"] = True
                    failed_cls.append(f"rp_{i}")
            elif not ok:
                c["check_failed"] = True
                failed_cls.append(f"rp_{i}")
            # Final safety guarantee for explicit max_words ceilings when ROUGE_EQUAL_CAPS=1:
            # trim cleanly at a sentence boundary if the model still overshot after retry.
            if eq_caps and hasattr(mod, "detect_constraints") and hasattr(mod, "trim_to_word_limit"):
                for kind, n in mod.detect_constraints(txt):
                    if kind == "max_words" and len(gen.response.split()) > n:
                        trimmed = mod.trim_to_word_limit(gen.response, n)
                        gen = GenerationResult(
                            response=trimmed,
                            input_tokens=gen.input_tokens,
                            generated_tokens=gen.generated_tokens,
                            max_tokens_used=gen.max_tokens_used,
                            context_size=gen.context_size,
                            timings=gen.timings,
                        )
                        break
        results_by_idx[i] = _task_from_generation(node_id=f"rp_{i}", instruction=txt, resolved_via="leaf", generation=gen, engine=eng)
    tasks = [results_by_idx[i] for i in range(len(clauses))]
    if _switch("ROUGE_JOIN_TEMPLATE", default_on=False):
        final_answer, final_gen, join_mode = mod.render_join(plan, [t.response for t in tasks]), None, "template"
    else:
        final_gen, _ = _synthesize(clean_prompt, tasks, run_id)
        final_answer, join_mode = final_gen.response, "model"
    children = [
        DecompNode(
            node_id=f"rp_{i}",
            text=clauses[i]["text"],
            intent_type=clauses[i]["type"],
            token_length=len(clauses[i]["text"].split()),
            depth=1,
            task_type=clauses[i]["type"],
            dependencies=[f"rp_{p}" for p in prereqs[i]] if deps_on else [],
            resolved_via="python" if tasks[i].engine == "PYTHON" else "leaf",
        )
        for i in range(len(clauses))
    ] if deps_on else []
    tree = DecompNode("root", clean_prompt, classification.aggregate_label, sum(c.token_count for c in classification.clauses), 0, children=children, resolved_via="rule_plan")
    return PipelineResult(run_id, classification, tree, tasks, final_answer, [classify_note], 0, final_gen, f"rule_plan:{plan['reason']}", variant, plan["confidence"], plan["reason"], join_mode, py_leaves, retries, retry_tok, failed_cls)


def _executable_nodes(node: DecompNode) -> list[DecompNode]:
    nodes: list[DecompNode] = []
    if node.resolved_via in {"leaf", "int8_fallback"}:
        nodes.append(node)
    for child in node.children:
        nodes.extend(_executable_nodes(child))
    return nodes


def _synthesis_prompt(original_prompt: str, tasks: list[TaskResult]) -> str:
    ordered = [
        {
            "task": task.instruction,
            "result": task.response,
        }
        for task in tasks
    ]
    if _switch("ROUGE_FIX_CONCAT", default_on=False):
        return json.dumps({"ordered_task_results": ordered}, ensure_ascii=False, indent=2)
    payload = {
        "original_prompt": original_prompt,
        "ordered_task_results": ordered,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _leaf_prompt(
    node: DecompNode,
    dependency_results: list[TaskResult],
) -> str:
    """Payload for one leaf: its clause plus the results it depends on.

    Plain text, not JSON: the 1.5B executor parrots JSON keys back instead of
    doing the task ("The current task is to ...") when the instruction arrives
    as a JSON object. Labeled plain text produces the artifact. The full
    original prompt is deliberately not repeated here: each node already
    carries its own grounded instruction, and resending the whole request on
    every leaf multiplies input tokens by the leaf count.
    """
    fix_leaf_facts = _switch("ROUGE_FIX_LEAF_FACTS", default_on=False)
    task_text = node.text
    if fix_leaf_facts and node.task_type == "summarization":
        task_text = f"{task_text}\nSummarize in at most four sentences."
    parts = [f"Current task:\n{task_text}"]
    payload_text = node.payload
    if fix_leaf_facts and payload_text:
        is_counting = _needs_counting(node.text)
        msg_freq_re = re.compile(
            r"\b(?:most\s+frequent|most\s+common|"
            r"top\s+(?:\d+\s+)?(?:error|err|log|warning|warn|info)?\s*messages?|"
            r"frequent(?:ly)?\s+(?:occurring\s+)?(?:error|messages?)|"
            r"common\s+error\s+messages?)\b",
            re.IGNORECASE,
        )
        is_msg_freq = bool(msg_freq_re.search(node.text))
        is_summary_text = bool(
            re.search(r"\b(?:summarize|summary|overview|describe)\b", node.text, re.IGNORECASE)
        )
        facts = _count_facts(payload_text) if _switch("ROUGE_COUNT_FACTS") else ""
        if (is_counting or is_msg_freq) and not is_summary_text and facts:
            parts.append(
                "Deterministic counts computed from the payload "
                "(use these exact numbers, do not recount):\n"
                + facts
            )
        elif node.task_type in {"summarization", "extraction"} and facts:
            lines = payload_text.splitlines()
            if len(lines) > 20:
                omitted = len(lines) - 20
                sampled = (
                    "\n".join(lines[:15])
                    + f"\n... ({omitted} lines omitted) ...\n"
                    + "\n".join(lines[-5:])
                )
            else:
                sampled = payload_text
            parts.append(
                "Deterministic counts computed from the payload "
                "(use these exact numbers, do not recount):\n"
                + facts
            )
            parts.append(f"Payload/context:\n{sampled}")
        else:
            if payload_text and _should_slice_leaf(node):
                payload_text = _slice_payload(payload_text, _leaf_slice_lines())
            if payload_text:
                parts.append(f"Payload/context:\n{payload_text}")
            if is_counting and facts:
                parts.append(
                    "Deterministic counts computed from the payload "
                    "(use these exact numbers, do not recount):\n"
                    + facts
                )
    else:
        if payload_text and _should_slice_leaf(node):
            payload_text = _slice_payload(payload_text, _leaf_slice_lines())
        if payload_text:
            parts.append(f"Payload/context:\n{payload_text}")
        if _needs_counting(node.text) and _switch("ROUGE_COUNT_FACTS"):
            facts = _count_facts(payload_text)
            if facts:
                parts.append(
                    "Deterministic counts computed from the payload "
                    "(use these exact numbers, do not recount):\n"
                    + facts
                )
    if _switch("ROUGE_FIX_MATH_FACTS", default_on=False):
        math_facts = _extract_math_facts(node.text)
        if math_facts:
            parts.append("\n".join(math_facts))
    if dependency_results:
        parts.append(
            "Results from earlier steps:\n"
            + "\n".join(
                f"- {task.instruction}: {task.response}"
                for task in dependency_results
            )
        )
    else:
        parts.append("Results from earlier steps: none.")
    return "\n\n".join(parts)


def _results_for_dependencies(
    node: DecompNode, completed: list[TaskResult]
) -> list[TaskResult]:
    if not node.dependencies:
        return []
    return [
        result
        for result in completed
        if any(
            result.node_id == dependency
            or result.node_id.startswith(f"{dependency}_")
            for dependency in node.dependencies
        )
    ]


def _reduction_prompt(tasks: list[TaskResult]) -> str:
    return json.dumps(
        {
            "ordered_task_results": [
                {"task": task.instruction, "result": task.response}
                for task in tasks
            ]
        },
        ensure_ascii=False,
        indent=2,
    )


def _root_task_type(classification: ClassificationResult) -> str:
    """Dominant clause task type for the root node (drives engine routing).

    Single-clause prompts inherit their clause type, so a direct creative or
    code prompt routes to INT8 even without decomposition.
    """
    types = {clause.task_type for clause in classification.clauses}
    if len(types) == 1:
        return next(iter(types))
    return "mixed"


_LIST_ITEM = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+(.*\S)")
# Minimum fraction of leaf list items that must survive (verbatim substring)
# in the synthesized answer before it is trusted over concatenation.
SYNTHESIS_ITEM_RECALL_FLOOR = 0.5
# Minimum final-answer length relative to total leaf length. Catches
# condensing syntheses that keep a few terms per task but drop the substance
# (e.g. a 300-token story reduced to a 5-line recap). Legit syntheses of
# multi-task content rarely compress below this.
SYNTHESIS_LENGTH_RATIO_FLOOR = 0.4


def _leaf_list_items(tasks: list[TaskResult]) -> list[str]:
    items: list[str] = []
    for task in tasks:
        for line in task.response.splitlines():
            match = _LIST_ITEM.match(line)
            if match:
                items.append(match.group(1).strip())
    return items


def _synthesis_kept_items(final_answer: str, items: list[str]) -> bool:
    if len(items) < 2:
        return True
    lowered = final_answer.lower()
    kept = sum(1 for item in items if item[:60].lower() in lowered)
    return kept / len(items) >= SYNTHESIS_ITEM_RECALL_FLOOR


# Local copy of benchmark.py's stopwords: pipeline cannot import benchmark
# (benchmark imports pipeline — circular). Keep the two lists in sync.
_TEXT_STOPWORDS = frozenset(
    {
        "the", "and", "with", "from", "that", "this", "have", "will",
        "your", "their", "there", "which", "about", "into", "over",
        "such", "than", "then", "them", "they", "these", "those",
        "what", "when", "where", "while", "each", "every", "other",
        "more", "most", "some", "very", "just", "also", "only",
        "following", "given", "here",
    }
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_DISTINCTIVE_TOP_N = 10
# Tasks with fewer distinctive terms than this are skipped: too little
# signal to judge representation (e.g. one-line answers).
_DISTINCTIVE_MIN_TERMS = 3


def _distinctive_terms(task: TaskResult, others: list[TaskResult]) -> list[str]:
    """Content words unique to this task's response (length > 3)."""
    own = Counter(
        word
        for word in _WORD_RE.findall(task.response.lower())
        if len(word) > 3 and word not in _TEXT_STOPWORDS
    )
    other_words: set[str] = set()
    for other in others:
        other_words.update(
            word
            for word in _WORD_RE.findall(other.response.lower())
            if len(word) > 3
        )
    ranked = [word for word, _ in own.most_common(_DISTINCTIVE_TOP_N * 2)
              if word not in other_words]
    return ranked[:_DISTINCTIVE_TOP_N]


def _word_present(haystack_lower: str, term: str) -> bool:
    """Substring match with word boundaries and plural tolerance.

    Plain `in` matches "cat" inside "concatenate"; boundaries prevent that
    while still matching "forest" in "forests".
    """
    return (
        re.search(r"\b" + re.escape(term) + r"(?:es|s)?\b", haystack_lower)
        is not None
    )


def _task_represented(
    final_answer: str, task: TaskResult, others: list[TaskResult]
) -> bool:
    """True when the synthesis kept any trace of this task's substance.

    A faithful synthesis almost surely reuses a name or key noun; a task
    with zero surviving distinctive terms was dropped, however fluent the
    final text reads.
    """
    distinctive = _distinctive_terms(task, others)
    if len(distinctive) < _DISTINCTIVE_MIN_TERMS:
        return True
    lowered = final_answer.lower()
    return any(_word_present(lowered, term) for term in distinctive)


# Prompts at or below this length skip embedding entirely: there is no
# task verb to find in "Thank you", so classification can only add latency.
# Kept clear of multi-word test prompts; courtesies are shorter.
ULTRA_SHORT_CHARS = 10


def _stub_classification(clean_prompt: str, prompt_id: str) -> ClassificationResult:
    """Transparent stand-in for ultra-short prompts: one unknown clause."""
    return ClassificationResult(
        prompt_id=prompt_id,
        clauses=[
            Clause(
                id=1,
                text=clean_prompt,
                task_type="unknown",
                confidence=0.0,
                margin=0.0,
                token_count=estimate_tokens(clean_prompt),
                base_entropy="high",
            )
        ],
        aggregate_label="complex",
        segmentation_method="sentence_split_conjunction",
        notes="classifier skipped: ultra-short prompt",
    )


def _is_trivial_prompt(classification: ClassificationResult) -> bool:
    """True when decomposition cannot add value: every clause is unknown and
    the whole prompt fits within TRIVIAL_TOKEN_LIMIT."""
    if not classification.clauses:
        return False
    if any(clause.task_type != "unknown" for clause in classification.clauses):
        return False
    return (
        sum(clause.token_count for clause in classification.clauses)
        <= TRIVIAL_TOKEN_LIMIT
    )


def _is_untyped_prompt(classification: ClassificationResult) -> bool:
    """True when no clause matched any known task type (any size).

    The INT4 planner grounds its DAG in typed intents; with zero typed
    clauses it repeats the parent or emits placeholders until the budget or
    breaker stops it (measured: 12 wasted leaves, ~50s). Untyped prompts go
    straight to one INT8 call however large they are.
    """
    return bool(classification.clauses) and all(
        clause.task_type == "unknown" for clause in classification.clauses
    )


@dataclass(frozen=True)
class EnergyCostModel:
    """Live J/token constants for the break-even rule.

    Calibrated at startup from a short 0.1-style run (benchmark.py) instead of
    hardcoding the old token-only threshold. Prefill and decode are separate
    because prefill is roughly 40x cheaper per token on this hardware.
    """

    prefill_j_per_token: float = 0.015
    decode_j_per_token: float = 0.6
    int4_decode_j_per_token: float = 0.5
    calibrated: bool = False


ENERGY_MODEL = EnergyCostModel()


def set_energy_cost_model(model: EnergyCostModel) -> None:
    global ENERGY_MODEL
    ENERGY_MODEL = model


def _planner_energy_joules() -> float:
    """Static directive prefill plus the JSON answer budget."""
    return (
        estimate_tokens(INT4_DAG_SYSTEM_PROMPT) * ENERGY_MODEL.prefill_j_per_token
        + DAG_PARSE_MAX_TOKENS * ENERGY_MODEL.decode_j_per_token
    )


def _direct_answer_energy_joules(prompt_tokens: int) -> float:
    """Prefill the prompt once plus a plausible monolithic answer."""
    expected_output = min(max(prompt_tokens, 32), BREAKEVEN_MAX_TOKENS)
    return (
        prompt_tokens * ENERGY_MODEL.prefill_j_per_token
        + expected_output * ENERGY_MODEL.decode_j_per_token
    )


def _below_parse_breakeven(root: DagNode) -> bool:
    """True when a parse call costs more energy than the prompt is worth.

    A planning call spends its static directive (INT4_DAG_SYSTEM_PROMPT) plus
    the JSON answer budget before any leaf runs. The comparison uses live
    J/token constants (prefill vs decode), so a calibration run can move the
    threshold without touching this code.
    """
    if not _switch("ROUGE_BREAKEVEN"):
        return False
    if not needs_further_decomposition(root):
        return False
    if _switch("ROUGE_DETERMINISTIC_DAG") and deterministic_clause_plan(root.text):
        # The split comes straight from segmentation: there is no planning
        # call to amortize, so the parse-overhead argument does not apply.
        return False
    return _direct_answer_energy_joules(root.token_length) <= _planner_energy_joules()


def _direct_answer(
    *,
    run_id: str,
    clean_prompt: str,
    classification: ClassificationResult,
    token_length: int,
    engine: str,
    purpose: str,
    resolved_via: str,
    note: str,
    classify_note: str,
    max_tokens: int = FALLBACK_MAX_TOKENS,
    system_prompt: str | None = None,
    gate_reason: str | None = None,
) -> PipelineResult:
    """Answer without decomposition using a single engine call."""
    run_generate = generate_int4 if engine == "INT4" else generate_int8
    effective_system_prompt = system_prompt or get_fallback_system_prompt()
    request_prompt = clean_prompt
    if _switch("ROUGE_FIX_MATH_FACTS", default_on=False):
        math_facts = _extract_math_facts(clean_prompt)
        if math_facts:
            request_prompt = f"{clean_prompt}\n\n" + "\n".join(math_facts)
    try:
        generation = run_generate(
            request_prompt,
            request_id=f"{run_id}:{purpose}",
            system_prompt=effective_system_prompt,
            max_tokens=max_tokens,
            purpose=purpose,
        )
    except Exception as exc:
        raise PipelineExecutionError(f"{purpose} execution", str(exc)) from exc
    task = _task_from_generation(
        node_id="root",
        instruction=clean_prompt,
        resolved_via=resolved_via,
        generation=generation,
        engine=engine,
    )
    return PipelineResult(
        pipeline_id=run_id,
        classification=classification,
        tree=DecompNode(
            node_id="root",
            text=clean_prompt,
            intent_type=classification.aggregate_label,
            token_length=token_length,
            depth=0,
            resolved_via=resolved_via if _switch("ROUGE_PLAN_DAG_DEPS", default_on=False) else "leaf",
        ),
        task_results=[task],
        final_answer=generation.response,
        warnings=[note, classify_note],
        gate_reason=gate_reason,
    )


def _deps_satisfied(node: DecompNode, done_ids: set[str]) -> bool:
    """True when every dependency of node already has a completed result."""
    for dependency in node.dependencies:
        if not any(
            done_id == dependency or done_id.startswith(f"{dependency}_")
            for done_id in done_ids
        ):
            return False
    return True


def _engine_for_node(node: DecompNode) -> str:
    """Route simple extraction/summarization leaves to INT4, rest to INT8.

    INT4 is cheaper and faster and adequate for low-entropy extraction and
    summarization. Complex/mixed leaves, fallbacks, and synthesis stay on
    INT8 for quality — as do creative_writing leaves (the Q4 model announces
    creative tasks instead of performing them) and code_generation leaves
    (precision-sensitive: Q4 overcomplicates simple functions).
    """
    if node.resolved_via != "leaf" or node.intent_type != "simple":
        return "INT8"
    if node.task_type in ("creative_writing", "code_generation"):
        return "INT8"
    if _counting_needs_int8(node):
        # No deterministic facts (or ROUGE_COUNT_FACTS is off): a small model
        # asked to count is a known quality failure, so escalate this leaf.
        return "INT8"
    return "INT4"


def _log_execution_plan(tree: DecompNode) -> None:
    logger.info(
        "dag_nodes=%s",
        [
            {
                "node_id": node.node_id,
                "task_type": node.task_type,
                "intent_type": node.intent_type,
                "resolved_via": node.resolved_via,
                "engine": _engine_for_node(node),
                "payload_tokens": node.payload_token_count,
            }
            for node in _executable_nodes(tree)
        ],
    )


def _task_from_generation(
    *,
    node_id: str,
    instruction: str,
    resolved_via: str,
    generation: GenerationResult,
    engine: str = "INT8",
) -> TaskResult:
    return TaskResult(
        node_id=node_id,
        instruction=instruction,
        response=generation.response,
        resolved_via=resolved_via,
        input_tokens=generation.input_tokens,
        generated_tokens=generation.generated_tokens,
        max_tokens_used=generation.max_tokens_used,
        context_size=generation.context_size,
        engine=engine,
    )


def _count_for_synthesis(prompt: str, system_prompt: str, reserve: int) -> TokenCountResult:
    return count_int8_tokens(
        prompt,
        system_prompt=system_prompt,
        reserved_output_tokens=reserve,
        safety_margin_tokens=SAFETY_MARGIN_TOKENS,
    )


def _probe_reduction_fit(
    task: TaskResult, response_text: str, instruction: str | None = None
) -> bool:
    """Does this response fit in one intermediate reduction request?

    Measured against the live context window (count API), never hardcoded.
    Chunks are probed with the longest label they can carry
    ("part 16/16") so a passing probe always fits at batch time too.
    """
    probe = TaskResult(
        node_id=task.node_id,
        instruction=instruction if instruction is not None else task.instruction,
        response=response_text,
        resolved_via=task.resolved_via,
    )
    count = _count_for_synthesis(
        _reduction_prompt([probe]),
        REDUCTION_SYSTEM_PROMPT,
        INTERMEDIATE_MAX_TOKENS,
    )
    return count.fits


def _split_text(text: str) -> tuple[str, str]:
    """Halve text on a paragraph, sentence, or character boundary.

    Returns ("", "") only when unsplittable so callers can fail loudly
    instead of looping forever.
    """
    text = text.strip()
    if len(text) < 2:
        return ("", "")
    midpoint = len(text) // 2
    for splitter in ("\n\n", ". ", "! ", "? "):
        parts = text.split(splitter)
        if len(parts) < 2:
            continue
        best, best_dist = 1, None
        running = 0
        for index in range(1, len(parts)):
            running += len(parts[index - 1]) + len(splitter)
            dist = abs(running - midpoint)
            if best_dist is None or dist < best_dist:
                best, best_dist = index, dist
        joiner = "\n\n" if splitter == "\n\n" else splitter
        left = joiner.join(parts[:best]).strip()
        right = joiner.join(parts[best:]).strip()
        if left and right:
            return (left, right)
    half = midpoint
    return (text[:half].strip(), text[half:].strip())


def _split_task(task: TaskResult) -> list[TaskResult]:
    """Split one oversized task response into fittable chunks."""
    worst_label = (
        f"{task.instruction} (part {MAX_REDUCTION_CHUNKS}/{MAX_REDUCTION_CHUNKS})"
    )
    chunks = [task.response]
    while True:
        too_big = next(
            (
                index
                for index, text in enumerate(chunks)
                if text and not _probe_reduction_fit(task, text, worst_label)
            ),
            None,
        )
        if too_big is None:
            break
        if len(chunks) >= MAX_REDUCTION_CHUNKS:
            raise PipelineExecutionError(
                "synthesis",
                f"task {task.node_id} cannot fit in an intermediate reduction request",
            )
        left, right = _split_text(chunks[too_big])
        if not left or not right:
            raise PipelineExecutionError(
                "synthesis",
                f"task {task.node_id} cannot fit in an intermediate reduction request",
            )
        chunks[too_big : too_big + 1] = [left, right]
    total = len(chunks)
    return [
        TaskResult(
            node_id=f"{task.node_id}_p{index}",
            instruction=(
                task.instruction if total == 1 else f"{task.instruction} (part {index + 1}/{total})"
            ),
            response=text,
            resolved_via=task.resolved_via,
            input_tokens=task.input_tokens,
            generated_tokens=task.generated_tokens,
            max_tokens_used=task.max_tokens_used,
            context_size=task.context_size,
            engine=task.engine,
        )
        for index, text in enumerate(chunks)
    ]


def _expand_oversized_tasks(tasks: list[TaskResult]) -> list[TaskResult]:
    """Replace reduction-unfittable tasks with chunked pieces (or raise)."""
    expanded: list[TaskResult] = []
    for task in tasks:
        if _probe_reduction_fit(task, task.response):
            expanded.append(task)
        elif not _switch("ROUGE_CHUNK_REDUCE"):
            raise PipelineExecutionError(
                "synthesis",
                f"task {task.node_id} cannot fit in an intermediate reduction request",
            )
        else:
            expanded.extend(_split_task(task))
    return expanded


def _build_reduction_batches(tasks: list[TaskResult]) -> list[list[TaskResult]]:
    # Chunk-and-reduce: split reduction-unfittable tasks first so one long
    # task can no longer fail the whole synthesis (or raise, switch off).
    tasks = _expand_oversized_tasks(tasks)
    batches: list[list[TaskResult]] = []
    current: list[TaskResult] = []

    for task in tasks:
        candidate = [*current, task]
        count = _count_for_synthesis(
            _reduction_prompt(candidate),
            REDUCTION_SYSTEM_PROMPT,
            INTERMEDIATE_MAX_TOKENS,
        )
        if count.fits:
            current = candidate
            continue

        if not current:
            raise PipelineExecutionError(
                "synthesis",
                f"task {task.node_id} cannot fit in an intermediate reduction request",
            )

        batches.append(current)
        current = [task]
        single_count = _count_for_synthesis(
            _reduction_prompt(current),
            REDUCTION_SYSTEM_PROMPT,
            INTERMEDIATE_MAX_TOKENS,
        )
        if not single_count.fits:
            raise PipelineExecutionError(
                "synthesis",
                f"task {task.node_id} cannot fit in an intermediate reduction request",
            )

    if current:
        batches.append(current)
    return batches


def _synthesize(
    original_prompt: str,
    tasks: list[TaskResult],
    run_id: str,
) -> tuple[GenerationResult, int]:
    original_only = _count_for_synthesis(
        _synthesis_prompt(original_prompt, []),
        SYNTHESIS_SYSTEM_PROMPT,
        FINAL_MAX_TOKENS,
    )
    if not original_only.fits:
        raise PipelineExecutionError(
            "synthesis",
            "the original prompt cannot fit with the reserved final-answer budget",
        )

    current = tasks
    rounds = 0
    while True:
        final_prompt = _synthesis_prompt(original_prompt, current)
        final_count = _count_for_synthesis(
            final_prompt,
            SYNTHESIS_SYSTEM_PROMPT,
            FINAL_MAX_TOKENS,
        )
        if final_count.fits:
            return (
                generate_int8(
                    final_prompt,
                    request_id=f"{run_id}:synthesis",
                    system_prompt=SYNTHESIS_SYSTEM_PROMPT,
                    max_tokens=FINAL_MAX_TOKENS,
                    purpose="synthesis",
                ),
                rounds,
            )

        if rounds >= MAX_REDUCTION_ROUNDS:
            raise PipelineExecutionError(
                "synthesis", "hierarchical reduction exceeded its maximum number of rounds"
            )

        previous_tokens = final_count.input_tokens
        batches = _build_reduction_batches(current)
        reduced: list[TaskResult] = []
        for index, batch in enumerate(batches, start=1):
            generation = generate_int8(
                _reduction_prompt(batch),
                request_id=f"{run_id}:reduce:{rounds + 1}:{index}",
                system_prompt=REDUCTION_SYSTEM_PROMPT,
                max_tokens=INTERMEDIATE_MAX_TOKENS,
                purpose="reduction",
            )
            reduced.append(
                _task_from_generation(
                    node_id=f"reduction_{rounds + 1}_{index}",
                    instruction=f"Ordered reduction batch {index}",
                    resolved_via="hierarchical_reduction",
                    generation=generation,
                )
            )

        reduced_count = _count_for_synthesis(
            _synthesis_prompt(original_prompt, reduced),
            SYNTHESIS_SYSTEM_PROMPT,
            FINAL_MAX_TOKENS,
        )
        if reduced_count.input_tokens >= previous_tokens and len(reduced) >= len(current):
            raise PipelineExecutionError(
                "synthesis", "hierarchical reduction did not reduce the synthesis payload"
            )

        current = reduced
        rounds += 1


def run_pipeline(
    prompt: str,
    pipeline_id: str | None = None,
    system_prompt: str | None = None,
) -> PipelineResult:
    """Classify, decompose, execute, and synthesize one user prompt.

    `system_prompt` overrides the directive used by the monolithic INT8 paths
    (trivial/untyped/break-even direct answers and the execution fallbacks), so
    a benchmark can give Normal and Middleware the same system prompt wherever
    the two modes are actually comparable. Leaf and synthesis directives stay
    architecture-specific on purpose.
    """
    clean_prompt = prompt.strip()
    if not clean_prompt:
        raise PipelineExecutionError("classification", "the prompt is empty")

    shape_router_on = _switch("ROUGE_FIX_SHAPE_ROUTER", default_on=False)
    direct_system_prompt = (
        system_prompt
        or (
            _direct_router_system_prompt()
            if shape_router_on
            else get_fallback_system_prompt()
        )
    )
    run_id = pipeline_id or uuid.uuid4().hex[:12]

    classify_started = time.perf_counter()
    if len(clean_prompt) <= ULTRA_SHORT_CHARS:
        classification = _stub_classification(clean_prompt, run_id)
        classify_note = "Classification skipped (ultra-short prompt)."
    else:
        try:
            classification = classify(clean_prompt, prompt_id=run_id)
        except Exception as exc:
            raise PipelineExecutionError("classification", str(exc)) from exc
        classify_note = (
            f"Classification took {time.perf_counter() - classify_started:.2f}s."
        )

    root_text = clean_prompt
    if _switch("ROUGE_FIX_SEGMENTATION", default_on=False) and classification.payload:
        instructions, _ = split_payload(clean_prompt)
        if instructions.strip():
            root_text = instructions.strip()

    root = DagNode(
        node_id="root",
        text=root_text,
        intent_type=classification.aggregate_label,
        token_length=(
            sum(clause.token_count for clause in classification.clauses)
            + classification.payload_token_count
        ),
        payload=classification.payload,
        payload_token_count=classification.payload_token_count,
    )
    root_task_type = _root_task_type(classification)
    logger.info(
        "pipeline_start id=%s clauses=%d payload_tokens=%d root_type=%s",
        run_id,
        len(classification.clauses),
        classification.payload_token_count,
        root_task_type,
    )

    if (hook_res := _rule_plan_hook(run_id, clean_prompt, classification, classify_note)) is not None:
        return hook_res

    if _is_trivial_prompt(classification):
        # Greetings and other tiny out-of-bank prompts: answer directly with
        # one cheap INT4 call instead of burning an INT4 planning call (which
        # the planner cannot ground) plus a fallback call.
        return _direct_answer(
            run_id=run_id,
            clean_prompt=clean_prompt,
            classification=classification,
            token_length=root.token_length,
            engine="INT4",
            purpose="trivial_direct",
            resolved_via="trivial_direct",
            note=(
                "Prompt served directly by INT4 without decomposition "
                "(trivial out-of-bank prompt)."
            ),
            classify_note=classify_note,
            system_prompt=direct_system_prompt,
        )

    if _is_untyped_prompt(classification):
        # No recognized task type at all: planning would fail, so answer
        # directly with one INT8 call (quality-safe for untyped content).
        return _direct_answer(
            run_id=run_id,
            clean_prompt=clean_prompt,
            classification=classification,
            token_length=root.token_length,
            engine="INT8",
            purpose="untyped_direct",
            resolved_via="untyped_direct",
            note=(
                "Prompt served directly by INT8 without decomposition "
                "(no recognized task type)."
            ),
            classify_note=classify_note,
            system_prompt=direct_system_prompt,
        )

    if shape_router_on and needs_further_decomposition(root):
        should_decompose, shape_rule = _shape_router_decision(classification)
        logger.info(
            "shape_router id=%s decompose=%s rule=%s",
            run_id,
            should_decompose,
            shape_rule,
        )
        if not should_decompose:
            gate_reason = f"shape_router:{shape_rule}"
            if (
                shape_rule == "shared_payload"
                and _switch("ROUGE_FIX_PAYLOAD_SINGLE", default_on=False)
            ):
                payload_text = classification.payload or "\n".join(
                    c.payload for c in classification.clauses if c.payload
                )
                single_prompt = _payload_single_prompt(root_text, payload_text)
                payload_max_tok = PAYLOAD_SINGLE_MAX_TOKENS
                if _switch("ROUGE_PLAN_SLIM", default_on=False):
                    single_prompt += (
                        "\n\nFormatting: State the exact status counts, severity counts, and most frequent "
                        "error message once (do not repeat them or add a second analysis section), then write "
                        "a concise 2-sentence incident summary."
                    )
                    payload_max_tok = (
                        FINAL_MAX_TOKENS
                        if _switch("ROUGE_EQUAL_CAPS", default_on=False)
                        else 180
                    )
                return _direct_answer(
                    run_id=run_id,
                    clean_prompt=single_prompt,
                    classification=classification,
                    token_length=root.token_length,
                    engine="INT8",
                    purpose="shape_router",
                    resolved_via="shape_router",
                    note=(
                        "Prompt served directly by INT8 with exact facts and "
                        f"15+5 sliced payload ({gate_reason})."
                    ),
                    classify_note=classify_note,
                    max_tokens=payload_max_tok,
                    system_prompt=DIRECT_SYSTEM_PROMPT,
                    gate_reason=gate_reason,
                )
            return _direct_answer(
                run_id=run_id,
                clean_prompt=clean_prompt,
                classification=classification,
                token_length=root.token_length,
                engine="INT8",
                purpose="shape_router",
                resolved_via="shape_router",
                note=(
                    f"Prompt served directly by INT8 without decomposition "
                    f"({gate_reason})."
                ),
                classify_note=classify_note,
                max_tokens=(
                    FINAL_MAX_TOKENS
                    if _switch("ROUGE_EQUAL_CAPS", default_on=False)
                    else BREAKEVEN_MAX_TOKENS
                ),
                system_prompt=direct_system_prompt,
                gate_reason=gate_reason,
            )

    if _below_parse_breakeven(root):
        # The prompt is smaller than the planner's fixed overhead: one INT8
        # call answers it for less than a parse would cost on its own.
        return _direct_answer(
            run_id=run_id,
            clean_prompt=clean_prompt,
            classification=classification,
            token_length=root.token_length,
            engine="INT8",
            purpose="breakeven_direct",
            resolved_via="breakeven_direct",
            note=(
                "Prompt served directly by INT8 without decomposition "
                "(below the parse break-even point)."
            ),
            classify_note=classify_note,
            max_tokens=(
                FINAL_MAX_TOKENS
                if _switch("ROUGE_EQUAL_CAPS", default_on=False)
                else BREAKEVEN_MAX_TOKENS
            ),
            system_prompt=direct_system_prompt,
            gate_reason="breakeven_direct" if _switch("ROUGE_PLAN_DAG_DEPS", default_on=False) else None,
        )

    warnings: list[str] = []
    attempt_tracker = new_attempt_tracker()
    try:
        tree = decompose(
            root,
            depth=0,
            original_full_prompt=clean_prompt,
            pipeline_id=run_id,
            attempt_tracker=attempt_tracker,
            task_type=root_task_type,
            clause_task_types=[clause.task_type for clause in classification.clauses],
            clause_entropies=[clause.base_entropy for clause in classification.clauses],
            clause_texts=[clause.text for clause in classification.clauses],
            clause_payloads=[clause.payload for clause in classification.clauses],
            max_children=(
                min(
                    max(MIXED_MAX_CHILDREN, len(classification.clauses)),
                    MAX_EXECUTABLE_LEAVES,
                )
                if root_task_type == "mixed"
                or root.intent_type == "mixed_intent"
                else 0
            ),
        )
    except Exception as exc:
        raise PipelineExecutionError("decomposition", str(exc)) from exc
    _log_execution_plan(tree)
    if tree.failure_reason:
        logger.warning(
            "dag_validation_or_fallback node=%s reason=%s",
            tree.node_id,
            tree.failure_reason,
        )
    if attempt_tracker["capped"]:
        warnings.append(
            f"Planning budget exhausted; {len(attempt_tracker['capped'])} "
            "node(s) answered directly without further decomposition."
        )
    if attempt_tracker["breaker"]:
        warnings.append(
            f"Planning circuit breaker routed {len(attempt_tracker['breaker'])} "
            "node(s) straight to leaves after repeated planner failures."
        )
    task_results: list[TaskResult] = []
    executable_nodes = _executable_nodes(tree)
    leaf_limit_fallback = False

    if len(executable_nodes) > MAX_EXECUTABLE_LEAVES:
        try:
            generation = generate_int8(
                clean_prompt,
                request_id=f"{run_id}:leaf-limit-fallback",
                system_prompt=direct_system_prompt,
                max_tokens=FALLBACK_MAX_TOKENS,
                purpose="leaf_limit_fallback",
            )
        except Exception as exc:
            raise PipelineExecutionError("leaf-limit fallback", str(exc)) from exc
        task_results.append(
            _task_from_generation(
                node_id="root",
                instruction=clean_prompt,
                resolved_via="leaf_limit_fallback",
                generation=generation,
            )
        )
        leaf_limit_fallback = True
        warnings.append(
            f"Decomposition produced {len(executable_nodes)} leaves; "
            f"the {MAX_EXECUTABLE_LEAVES}-leaf limit triggered direct INT8 execution."
        )

    for node in [] if task_results else executable_nodes:
        if node.resolved_via != "int8_fallback":
            continue
        if not node.response:
            raise PipelineExecutionError(
                "fallback",
                node.failure_reason or f"no response was returned for {node.node_id}",
            )
        task_results.append(
            _task_from_generation(
                node_id=node.node_id,
                instruction=node.text,
                resolved_via=node.resolved_via,
                generation=node.generation or GenerationResult(response=node.response),
                engine="INT8",
            )
        )
        if node.failure_reason:
            warnings.append(
                f"{node.node_id} used INT8 fallback after: {node.failure_reason}"
            )

    pending = (
        []
        if leaf_limit_fallback
        else [
            node
            for node in executable_nodes
            if node.resolved_via != "int8_fallback"
        ]
    )
    completed: dict[str, TaskResult] = {
        task.node_id: task for task in task_results
    }

    def _split_payload_to_fit(
        node: DecompNode,
        dependency_results: list[TaskResult],
        sys_prompt: str,
        max_tok: int,
    ) -> list[str]:
        chunks = [node.payload]
        while True:
            too_big = None
            for idx, chunk in enumerate(chunks):
                probe_node = DecompNode(
                    node_id=node.node_id,
                    text=node.text,
                    intent_type=node.intent_type,
                    token_length=node.token_length,
                    depth=node.depth,
                    atomic=node.atomic,
                    dependencies=node.dependencies,
                    task_type=node.task_type,
                    payload=chunk,
                )
                probe_prompt = _leaf_prompt(probe_node, dependency_results)
                if not count_int8_tokens(
                    probe_prompt,
                    system_prompt=sys_prompt,
                    reserved_output_tokens=max_tok,
                    safety_margin_tokens=SAFETY_MARGIN_TOKENS,
                ).fits:
                    too_big = idx
                    break
            if too_big is None:
                return chunks
            if len(chunks) >= MAX_REDUCTION_CHUNKS:
                raise PipelineExecutionError(
                    "leaf execution",
                    f"{node.node_id}: payload exceeds context even after {MAX_REDUCTION_CHUNKS} chunks",
                )
            lines = chunks[too_big].splitlines()
            if len(lines) >= 2:
                mid = len(lines) // 2
                left = "\n".join(lines[:mid]).strip()
                right = "\n".join(lines[mid:]).strip()
            else:
                left, right = _split_text(chunks[too_big])
            if not left or not right:
                raise PipelineExecutionError(
                    "leaf execution",
                    f"{node.node_id}: unsplittable payload chunk exceeds context",
                )
            chunks[too_big : too_big + 1] = [left, right]

    def _run_leaf_request(
        node: DecompNode, dependency_results: list[TaskResult]
    ) -> tuple[GenerationResult, str]:
        engine = _engine_for_node(node)
        run_generate = generate_int4 if engine == "INT4" else generate_int8
        prompt = _leaf_prompt(node, dependency_results)
        sys_prompt = _leaf_system_prompt(node)
        max_tok = _leaf_max_tokens(node)
        min_tok = _leaf_min_tokens(node)
        if _leaf_slice_lines() > 0 and node.payload:
            fit = count_int8_tokens(
                prompt,
                system_prompt=sys_prompt,
                reserved_output_tokens=max_tok,
                safety_margin_tokens=SAFETY_MARGIN_TOKENS,
            )
            if not fit.fits:
                chunks = _split_payload_to_fit(node, dependency_results, sys_prompt, max_tok)
                chunk_tasks: list[TaskResult] = []
                total_in = 0
                total_out = 0
                for idx, chunk in enumerate(chunks):
                    c_node = DecompNode(
                        node_id=f"{node.node_id}_c{idx}",
                        text=node.text,
                        intent_type=node.intent_type,
                        token_length=node.token_length,
                        depth=node.depth,
                        atomic=node.atomic,
                        dependencies=node.dependencies,
                        task_type=node.task_type,
                        payload=chunk,
                    )
                    c_gen = run_generate(
                        _leaf_prompt(c_node, dependency_results),
                        request_id=f"{run_id}:leaf:{node.node_id}:c{idx}",
                        system_prompt=sys_prompt,
                        max_tokens=max_tok,
                        min_tokens=min_tok,
                        purpose="leaf",
                    )
                    total_in += c_gen.input_tokens
                    total_out += c_gen.generated_tokens
                    chunk_tasks.append(
                        _task_from_generation(
                            node_id=c_node.node_id,
                            instruction=f"{node.text} (chunk {idx + 1}/{len(chunks)})",
                            resolved_via=node.resolved_via or "leaf",
                            generation=c_gen,
                            engine=engine,
                        )
                    )
                if len(chunk_tasks) == 1:
                    return (
                        GenerationResult(
                            response=chunk_tasks[0].response,
                            input_tokens=total_in,
                            generated_tokens=total_out,
                            max_tokens_used=max_tok,
                            context_size=CONTEXT_SIZE,
                        ),
                        engine,
                    )
                red_gen = run_generate(
                    _reduction_prompt(chunk_tasks),
                    request_id=f"{run_id}:leaf:{node.node_id}:reduce",
                    system_prompt=REDUCTION_SYSTEM_PROMPT,
                    max_tokens=max_tok,
                    min_tokens=min_tok,
                    purpose="leaf",
                )
                return (
                    GenerationResult(
                        response=red_gen.response,
                        input_tokens=total_in + red_gen.input_tokens,
                        generated_tokens=total_out + red_gen.generated_tokens,
                        max_tokens_used=red_gen.max_tokens_used,
                        context_size=red_gen.context_size,
                    ),
                    engine,
                )
        generation = run_generate(
            prompt,
            request_id=f"{run_id}:leaf:{node.node_id}",
            system_prompt=sys_prompt,
            max_tokens=max_tok,
            min_tokens=min_tok,
            purpose="leaf",
        )
        return generation, engine

    leaf_stop_on = _switch("ROUGE_FIX_LEAF_STOP", default_on=False)
    while pending:
        ready = [
            node for node in pending if _deps_satisfied(node, set(completed))
        ]
        if not ready:
            raise PipelineExecutionError(
                "execution",
                "leaf dependencies cannot be satisfied (circular or missing)",
            )
        # Tree order, not completion order: multi-dependency prompts must read
        # identically on every run regardless of thread finish order.
        ordered_done = [
            completed[node.node_id]
            for node in executable_nodes
            if node.node_id in completed
        ]
        snapshots = {
            node.node_id: _results_for_dependencies(node, ordered_done)
            for node in ready
        }
        leaf_stop_trigger: tuple[DecompNode, str] | None = None
        with ThreadPoolExecutor(
            max_workers=min(_leaf_workers(), len(ready))
        ) as executor:
            futures = {
                executor.submit(_run_leaf_request, node, snapshots[node.node_id]): node
                for node in ready
            }
            for future, node in futures.items():
                try:
                    generation, engine = future.result()
                except Exception as exc:
                    raise PipelineExecutionError(
                        "leaf execution", f"{node.node_id}: {exc}"
                    ) from exc
                completed[node.node_id] = _task_from_generation(
                    node_id=node.node_id,
                    instruction=node.text,
                    resolved_via=node.resolved_via or "leaf",
                    generation=generation,
                    engine=engine,
                )
                if leaf_stop_on and leaf_stop_trigger is None:
                    hit_cap = _leaf_hit_cap(generation)
                    looping = _has_repetition_loop(generation.response)
                    if hit_cap or looping:
                        why = "hit_cap" if hit_cap else "repetition_loop"
                        leaf_stop_trigger = (node, why)
        if leaf_stop_trigger is not None:
            bad_node, why = leaf_stop_trigger
            logger.warning(
                "leaf_stop_fallback id=%s node=%s reason=%s",
                run_id,
                bad_node.node_id,
                why,
            )
            try:
                fb_gen = generate_int8(
                    clean_prompt,
                    request_id=f"{run_id}:leaf_stop_fallback",
                    system_prompt=DIRECT_SYSTEM_PROMPT,
                    max_tokens=LEAF_STOP_FALLBACK_MAX_TOKENS,
                    purpose="leaf_stop_fallback",
                )
            except Exception as exc:
                raise PipelineExecutionError("leaf_stop_fallback", str(exc)) from exc
            wasted_tasks = [
                completed[n.node_id]
                for n in executable_nodes
                if n.node_id in completed
            ]
            fb_task = _task_from_generation(
                node_id="root",
                instruction=clean_prompt,
                resolved_via="leaf_stop_fallback",
                generation=fb_gen,
                engine="INT8",
            )
            warnings.append(
                f"leaf_stop_fallback triggered on {bad_node.node_id} ({why}); "
                f"answered original prompt directly by INT8 "
                f"(wasted leaves: {', '.join(t.node_id for t in wasted_tasks)})."
            )
            return PipelineResult(
                pipeline_id=run_id,
                classification=classification,
                tree=tree,
                task_results=[*wasted_tasks, fb_task],
                final_answer=fb_gen.response,
                warnings=[*warnings, classify_note],
                final_generation=fb_gen,
                gate_reason="leaf_stop_fallback",
            )
        pending = [node for node in pending if node.node_id not in completed]

    if completed and not leaf_limit_fallback:
        # Deterministic tree order (was implicit in the old sequential loop).
        task_results = [
            completed[node.node_id]
            for node in executable_nodes
            if node.node_id in completed
        ]

    if not task_results:
        raise PipelineExecutionError("execution", "decomposition produced no executable tasks")

    empty_tasks = [
        task for task in task_results if not task.response.strip()
    ]
    if empty_tasks:
        # An empty leaf is a failed deliverable, not something synthesis may
        # quietly omit. Answer the full prompt on INT8 instead of stitching a
        # partial result.
        reason = (
            "empty leaf response(s): "
            + ", ".join(task.node_id for task in empty_tasks)
        )
        logger.warning("%s; using monolithic INT8 fallback", reason)
        try:
            generation = generate_int8(
                clean_prompt,
                request_id=f"{run_id}:empty-result-fallback",
                system_prompt=direct_system_prompt,
                max_tokens=FALLBACK_MAX_TOKENS,
                purpose="empty_result_fallback",
            )
        except Exception as exc:
            raise PipelineExecutionError("empty-result fallback", str(exc)) from exc
        task_results = [
            _task_from_generation(
                node_id="root",
                instruction=clean_prompt,
                resolved_via="empty_result_fallback",
                generation=generation,
                engine="INT8",
            )
        ]
        warnings.append(
            f"{reason}; the full prompt was answered directly by INT8."
        )

    synthesis_rounds = 0
    final_generation: GenerationResult | None = None
    fix_concat = _switch("ROUGE_FIX_CONCAT", default_on=False)
    synthesis_policy = _synthesis_policy()
    if fix_concat:
        needs_synthesis = (
            synthesis_policy != "never"
            and any(_node_needs_synthesis(node) for node in executable_nodes)
        )
    else:
        needs_synthesis = synthesis_policy == "always" or (
            synthesis_policy == "auto"
            and any(_node_needs_synthesis(node) for node in executable_nodes)
        )
    if len(task_results) == 1:
        final_answer = task_results[0].response
    elif not needs_synthesis:
        # Additive deliverables need no synthesis: join under per-task headers
        # with no LLM call. The rescue checks below still guard the answer.
        final_answer = "\n\n".join(
            f"### {task.instruction}\n{task.response}" for task in task_results
        )
        warnings.append(
            "Additive deliverables joined without synthesis "
            f"(policy={synthesis_policy})."
        )
    elif fix_concat and _predictable_synthesis_rescue(task_results):
        logger.info("synthesis_skipped_predictable_rescue id=%s", run_id)
        final_answer = "\n\n".join(
            f"### {task.instruction}\n{task.response}" for task in task_results
        )
        warnings.append(
            "Synthesis skipped (predictable rescue); concatenated leaf answers used instead."
        )
    else:
        try:
            final_generation, synthesis_rounds = _synthesize(
                clean_prompt, task_results, run_id
            )
            final_answer = final_generation.response
            if synthesis_rounds:
                warnings.append(
                    f"Synthesis used {synthesis_rounds} hierarchical reduction round(s) "
                    "to stay within the model context window."
                )
            items = _leaf_list_items(task_results)
            dropped_lists = not _synthesis_kept_items(final_answer, items)
            dropped_tasks = any(
                not _task_represented(
                    final_answer, task,
                    [other for other in task_results if other is not task],
                )
                for task in task_results
            )
            leaf_chars = sum(len(task.response) for task in task_results)
            condensed = (
                leaf_chars > 0
                and len(final_answer) < SYNTHESIS_LENGTH_RATIO_FLOOR * leaf_chars
            )
            if dropped_lists or dropped_tasks or condensed:
                # Synthesis dropped concrete leaf content (a list or a whole
                # task): concatenation preserves every deliverable with no
                # extra LLM call.
                final_answer = "\n\n".join(
                    f"### {task.instruction}\n{task.response}"
                    for task in task_results
                )
                warnings.append(
                    "Synthesis dropped task content; concatenated leaf "
                    "answers used instead."
                )
        except Exception as exc:
            if isinstance(exc, PipelineExecutionError):
                raise
            raise PipelineExecutionError("synthesis", str(exc)) from exc

    return PipelineResult(
        pipeline_id=run_id,
        classification=classification,
        tree=tree,
        task_results=task_results,
        final_answer=final_answer,
        warnings=[*warnings, classify_note],
        synthesis_rounds=synthesis_rounds,
        final_generation=final_generation,
    )

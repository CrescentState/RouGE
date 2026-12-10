"""Aggregate per-clause labels into the prompt-level label (plan 4.4.3).

Rules:
  - single clause -> its own entropy
  - all clauses same task_type -> that entropy
  - same entropy, different types -> that entropy
  - different types with different entropy -> mixed_intent
"""
from __future__ import annotations
import json
import logging
import pathlib
import re

from .contracts import ClassificationResult, Clause, Label, TaskType
from .segment import segment_with_payload
from .entropy import base_entropy_of, escalate, estimate_tokens
from .embedder import embed, embed_many, cosine, get_backend
from .contracts import CONF_FLOOR, MARGIN, FALLBACK_CONF_FLOOR, FALLBACK_MARGIN

logger = logging.getLogger(__name__)

_BANK: dict[str, list[tuple[str, list[float]]]] | None = None
_BANK_PATH = pathlib.Path(__file__).parent / "bank" / "prototype_bank.json"
_VECTORS_PATH = pathlib.Path(__file__).parent / "bank" / "prototype_vectors.json"


def _bank_fingerprint() -> str:
    import hashlib

    return hashlib.sha256(_BANK_PATH.read_bytes()).hexdigest()


def _read_cached_vectors() -> dict | None:
    """Cached anchor vectors keyed by bank-file hash, or None.

    Any problem (missing/stale/corrupt file) means recompute — caching must
    never break classification. Backend switches are caught by the probe in
    _load_bank (hash-fallback and MiniLM vectors differ), so no backend key
    is needed here.
    """
    try:
        payload = json.loads(_VECTORS_PATH.read_text())
    except (FileNotFoundError, ValueError, OSError):
        return None
    if not isinstance(payload, dict) or payload.get("sha") != _bank_fingerprint():
        return None
    vectors = payload.get("vectors")
    if not isinstance(vectors, dict):
        return None
    return vectors


def _write_cached_vectors(vectors: dict[str, list[list[float]]]) -> None:
    try:
        _VECTORS_PATH.write_text(
            json.dumps({"sha": _bank_fingerprint(), "vectors": vectors})
        )
    except OSError:
        pass


def _load_bank() -> dict[str, list[tuple[str, list[float]]]]:
    global _BANK
    if _BANK is None:
        try:
            data = json.loads(_BANK_PATH.read_text())
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Prototype bank not found at {_BANK_PATH}. "
                "Place classifier/bank/prototype_bank.json or configure a custom path."
            )
        if not data:
            return {}
        cached = _read_cached_vectors()
        if cached is not None:
            try:
                first_type = next(iter(data))
                probe = embed(data[first_type][0]) if data[first_type] else None
                cached_first = (cached.get(first_type) or [None])[0]
                if (
                    probe is not None
                    and cached_first is not None
                    and len(cached_first) == len(probe)
                    and cosine(probe, cached_first) > 0.999
                    and set(cached) == set(data)
                    and all(
                        len(cached[ttype]) == len(examples)
                        for ttype, examples in data.items()
                    )
                ):
                    _BANK = {
                        ttype: list(zip(examples, cached[ttype]))
                        for ttype, examples in data.items()
                    }
                    return _BANK
            except (KeyError, TypeError, IndexError):
                pass
        _BANK = {}
        for ttype, examples in data.items():
            vecs = embed_many(examples) if examples else []
            _BANK[ttype] = list(zip(examples, vecs, strict=True))
        _write_cached_vectors(
            {ttype: [vec for _, vec in pairs] for ttype, pairs in _BANK.items()}
        )
    return _BANK


# A margin below TIE_CUSHION is a near-tie. It must never be presented as a
# confident low-entropy label: the type is ambiguous, so its entropy is forced
# high (INT8) while the best guess is kept. The hash-fallback embedder has
# much smaller raw gaps by construction, so it keeps its own calibrated
# cushion instead of collapsing every CPU-only match to unknown.
TIE_CUSHION = 0.10
FALLBACK_TIE_CUSHION = FALLBACK_MARGIN

# Deterministic guard for an explicit code deliverable. Prototype similarity
# puts "write a Python script that parses this log ..." closest to extraction
# because the sentence is full of data nouns; the imperative + artifact pair
# is unambiguous and must route to code generation (INT8).
_CODE_ACTION = re.compile(
    r"\b(?:write|implement|generate|create|fix)\b", re.IGNORECASE
)
_CODE_ARTIFACT = re.compile(
    r"\b(?:scripts?|functions?|code|programs?|python|sql|regex|regexes)\b",
    re.IGNORECASE,
)
# A code word after a prose/document topic describes the subject, not the
# deliverable: "write a poem about code", "report on code quality". Without
# this guard the action+artifact override would send creative/document tasks
# to the code leaf. "write a Python script about a poem" is unaffected because
# the artifact comes before the topic.
_PROSE_TOPIC = re.compile(
    r"\b(?:poem|story|tale|haiku|song|lyric|limerick|fable|scene|monologue|"
    r"eulogy|vows|novel|screenplay|letter|memo|blog|post|article|essay|"
    r"report|summary|review|documentation|explanation|description|overview|"
    r"guide|tutorial)\b",
    re.IGNORECASE,
)
_FICTION_TOPIC = re.compile(
    r"\b(?:poem|story|tale|haiku|song|lyric|limerick|fable|scene|monologue|"
    r"eulogy|vows|novel|screenplay)\b",
    re.IGNORECASE,
)
_TOPIC_LINK = re.compile(
    r"\b(?:about|on|regarding|concerning|featuring|where|in\s+which|"
    r"of|in|using|with|that|which|to|for)\b",
    re.IGNORECASE,
)


def _type_score(vec: list[float], pairs: list[tuple[str, list[float]]]) -> float:
    return max(cosine(vec, v) for _, v in pairs)


def _apply_task_override(text: str, task_type: TaskType) -> TaskType:
    action = _CODE_ACTION.search(text)
    artifact = _CODE_ARTIFACT.search(text)
    if not (action and artifact) or action.start() > artifact.start():
        return task_type
    for topic in _PROSE_TOPIC.finditer(text):
        if topic.start() >= artifact.start():
            break
        if _TOPIC_LINK.search(text[topic.end():artifact.start()]):
            if _FICTION_TOPIC.search(text[:artifact.start()]):
                return "creative_writing"
            return task_type
    return "code_generation"


def _tie_cushion() -> float:
    return (
        FALLBACK_TIE_CUSHION
        if get_backend() == "hash-fallback"
        else TIE_CUSHION
    )


def classify_clause(text: str) -> tuple[TaskType, float, float]:
    return _decide(embed(text))


def _decide(vec: list[float]) -> tuple[TaskType, float, float]:
    """Bank match + thresholds for one pre-embedded vector."""
    sims: dict[str, float] = {}
    for ttype, pairs in _load_bank().items():
        if not pairs:
            continue
        sims[ttype] = _type_score(vec, pairs)
    if not sims:
        return "unknown", 0.0, 0.0
    ranked = sorted(sims.items(), key=lambda kv: kv[1], reverse=True)
    best_type, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    # select thresholds per backend (classify-time, no import side-effects)
    if get_backend() == "hash-fallback":
        conf_floor = FALLBACK_CONF_FLOOR
        cushion = FALLBACK_TIE_CUSHION
    else:
        conf_floor = CONF_FLOOR
        cushion = TIE_CUSHION
    gap = best - second
    # clamp outputs to Clause contract ranges before rounding
    conf_out = round(max(0.0, min(1.0, best)), 4)
    gap_out = round(max(0.0, min(2.0, gap)), 4)
    if best < conf_floor:
        return "unknown", conf_out, gap_out
    if gap < cushion:
        # Keep the best guess but mark it as ambiguous. classify() raises its
        # entropy to high, so the label can never be a confident low-entropy
        # routing decision.
        return best_type, round(conf_out * 0.85, 4), gap_out
    return best_type, conf_out, gap_out

_INSTRUCTION_SPLIT = re.compile(r":\s+")


def _match_text(clause: str) -> str:
    """Text used for prototype matching: the instruction head of a clause.

    Prompts like "Extract all dates from this text: <long pasted content>"
    embed near the attachment when matched whole, sinking below the
    confidence floor. The head before the first colon carries the task verb;
    use it when it looks like an instruction (short), else the full clause.
    """
    head = _INSTRUCTION_SPLIT.split(clause, maxsplit=1)[0].strip()
    if head and len(head) <= 200 and len(head) < len(clause.strip()):
        return head
    return clause


def classify(prompt: str, prompt_id: str = "adhoc") -> ClassificationResult:
    clauses: list[Clause] = []
    texts, payload = segment_with_payload(prompt)
    payload_tokens = estimate_tokens(payload) if payload else 0
    # One batched encode for all instruction clauses instead of one round trip
    # each. Payload is never embedded or typed as a clause.
    vecs = embed_many([_match_text(text) for text in texts])
    cushion = _tie_cushion()
    for i, (text, vec) in enumerate(zip(texts, vecs), start=1):
        ttype, conf, margin = _decide(vec)
        ttype = _apply_task_override(text, ttype)
        toks = estimate_tokens(text)
        base = base_entropy_of(ttype)
        if ttype != "unknown" and margin < cushion:
            # Near-tie: keep the best guess for continuity but route it as
            # high entropy (INT8), never as a confident low-entropy label.
            base = "high"
        # Length escalation uses instruction tokens only. A 1,000-token log
        # block must not turn a short summarization instruction into "high".
        clauses.append(Clause(
            id=i, text=text, task_type=ttype, confidence=conf,
            margin=margin, token_count=toks,
            base_entropy=escalate(base, toks),
            payload=payload, payload_token_count=payload_tokens,
        ))
    result = ClassificationResult(
        prompt_id=prompt_id, clauses=clauses,
        aggregate_label=_aggregate(clauses),
        segmentation_method="sentence_split_conjunction",
        payload=payload,
        payload_token_count=payload_tokens,
    )
    logger.info(
        "clause_count=%d payload_tokens=%d clauses=%s",
        len(clauses),
        payload_tokens,
        [
            {
                "id": clause.id,
                "task_type": clause.task_type,
                "confidence": clause.confidence,
                "margin": clause.margin,
                "tokens": clause.token_count,
            }
            for clause in clauses
        ],
    )
    return result

def _aggregate(clauses: list[Clause]) -> Label:
    """Aggregate per-clause labels into the prompt-level label.

    Rules:
      - no clauses -> simple
      - single clause -> its own entropy
      - all clauses same task_type -> that entropy
      - different task types -> mixed_intent (conservative: any intent mix
        triggers the mixed-intent path, prompting DAG decomposition).
      - same entropy across all clauses -> _simple_or_complex(entropies)
    """
    if not clauses:
        return "simple"
    entropies = {c.base_entropy for c in clauses}
    types = {c.task_type for c in clauses}
    if len(types) > 1:
        return "mixed_intent"
    if len(entropies) > 1:
        return "mixed_intent"
    return _simple_or_complex(entropies)

def _simple_or_complex(e: set[str]) -> Label:
    return "complex" if e == {"high"} else "simple"
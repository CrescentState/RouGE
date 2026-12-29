"""Rule-based planner Variant B (broader, hybrid lexicon + embedder tie-break).

Implements the shared Variant A/B interface:
  - rules_plan(prompt: str, classification) -> Optional[RulePlan]
  - solve_arithmetic(text: str) -> Optional[str]
  - render_join(plan: RulePlan, leaf_outputs: list[str]) -> str

Zero LLM calls inside rules_plan or render_join. Safe arithmetic parser only (no eval).
"""
from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Optional, TypedDict


class ClausePlan(TypedDict, total=False):
    text: str
    type: str
    difficulty: str
    route: str
    max_tokens: int
    signal: str  # optional metadata: "lexicon" | "embedder" | "inherited" | "none"


class RulePlan(TypedDict):
    decision: str  # "split" | "single"
    clauses: list[ClausePlan]
    deps: list[list[int]]  # [[later_idx, earlier_idx], ...]
    confidence: float
    reason: str


# --------------------------------------------------------------------------- #
# Arithmetic solver (reuses v4.1 ROUGE_FIX_MATH_FACTS helper when present)
# --------------------------------------------------------------------------- #

_CIRCLE_AREA_RE = re.compile(
    r"\barea\s+of\s+(?:a\s+)?circle\s+(?:with\s+|of\s+)?radius\s+([+-]?\d[\d,]*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_TEMP_CONV_RE = re.compile(
    r"\bconvert\s+([+-]?\d[\d,]*(?:\.\d+)?)\s*"
    r"(?:degrees?\s+|°\s*)?(fahrenheit|celsius|f|c)\s+to\s+"
    r"(?:degrees?\s+|°\s*)?(fahrenheit|celsius|f|c)\b",
    re.IGNORECASE,
)
_SECONDS_IN_RE = re.compile(
    r"\bhow\s+many\s+seconds(?:\s+are)?\s+in\s+(\d[\d,]*(?:\.\d+)?)\s+"
    r"(seconds?|minutes?|hours?|days?|weeks?)\b",
    re.IGNORECASE,
)
_SIMPLE_PCT_RE = re.compile(
    r"\b(?:calculate|compute|what\s+is|find)?\s*"
    r"([+-]?\d[\d,]*(?:\.\d+)?)\s*%\s+of\s+"
    r"([+-]?\d[\d,]*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_SIMPLE_SUB_FROM_RE = re.compile(
    r"\bsubtract\s+([+-]?\d[\d,]*(?:\.\d+)?)\s+from\s+([+-]?\d[\d,]*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_SIMPLE_VERB_PAIR_RE = re.compile(
    r"\b(add|subtract|multiply|divide)\s+"
    r"([+-]?\d[\d,]*(?:\.\d+)?)\s+(?:and|by|\+|-|\*|/)\s+"
    r"([+-]?\d[\d,]*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_SIMPLE_BIN_RE = re.compile(
    r"^\s*(?:calculate|compute|what\s+is|evaluate)?\s*"
    r"([+-]?\d[\d,]*(?:\.\d+)?)\s*([+\-*/])\s*([+-]?\d[\d,]*(?:\.\d+)?)"
    r"\s*\??\s*$",
    re.IGNORECASE,
)


def _to_dec(raw: str) -> Optional[Decimal]:
    try:
        return Decimal(raw.replace(",", "").strip())
    except InvalidOperation:
        return None


def _fmt_dec(val: Decimal, max_dp: int = 6) -> str:
    if val == val.to_integral_value():
        return str(int(val))
    quant = Decimal("1").scaleb(-max_dp)
    rounded = val.quantize(quant, rounding=ROUND_HALF_UP)
    s = format(rounded, "f").rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def solve_arithmetic(text: str) -> Optional[str]:
    """Safely solve simple unambiguous arithmetic without eval."""
    if not text or not text.strip():
        return None
    stripped = text.strip()
    # Reject anything that looks like code or injection attempts
    if re.search(r"(__import__|eval\s*\(|exec\s*\(|os\.|sys\.|open\s*\(|def\s+|lambda\b|;)", stripped, re.IGNORECASE):
        return None

    # Reject multiple % expressions in one string (ambiguous)
    if len(_SIMPLE_PCT_RE.findall(stripped)) > 1:
        return None

    # 1. Reuse v4.1's safe _extract_math_facts helper if available
    try:
        from pipeline import _extract_math_facts

        facts = _extract_math_facts(stripped)
        if len(facts) == 1:
            m = re.fullmatch(r"The exact result is ([+-]?\d+(?:\.\d+)?)\.", facts[0])
            if m:
                return m.group(1)
        elif len(facts) > 1:
            return None  # ambiguous multiple expressions
    except Exception:
        pass

    # 2. Extra safe patterns required by Variant B
    m = _CIRCLE_AREA_RE.search(stripped)
    if m:
        r = _to_dec(m.group(1))
        if r is None or r < 0:
            return None
        area = Decimal(str(math.pi)) * r * r
        return _fmt_dec(area, max_dp=2)

    m = _TEMP_CONV_RE.search(stripped)
    if m:
        val = _to_dec(m.group(1))
        if val is None:
            return None
        src = m.group(2).lower()[0]
        dst = m.group(3).lower()[0]
        if src == "f" and dst == "c":
            return _fmt_dec((val - Decimal("32")) * Decimal("5") / Decimal("9"), max_dp=2)
        if src == "c" and dst == "f":
            return _fmt_dec(val * Decimal("9") / Decimal("5") + Decimal("32"), max_dp=2)
        return None

    m = _SECONDS_IN_RE.search(stripped)
    if m:
        n = _to_dec(m.group(1))
        if n is None or n < 0:
            return None
        unit = m.group(2).lower().rstrip("s")
        mult = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800}.get(unit)
        if mult is not None:
            return _fmt_dec(n * Decimal(mult))

    # 3. Standalone fallbacks for percent / verbs / simple binary expr
    m = _SIMPLE_PCT_RE.search(stripped)
    if m:
        pct, base = _to_dec(m.group(1)), _to_dec(m.group(2))
        if pct is not None and base is not None:
            return _fmt_dec((pct / Decimal("100")) * base)

    m = _SIMPLE_SUB_FROM_RE.search(stripped)
    if m:
        a, b = _to_dec(m.group(1)), _to_dec(m.group(2))
        if a is not None and b is not None:
            return _fmt_dec(b - a)

    m = _SIMPLE_VERB_PAIR_RE.search(stripped)
    if m:
        verb = m.group(1).lower()
        a, b = _to_dec(m.group(2)), _to_dec(m.group(3))
        if a is not None and b is not None:
            if verb == "add":
                return _fmt_dec(a + b)
            if verb == "subtract":
                return _fmt_dec(a - b)
            if verb == "multiply":
                return _fmt_dec(a * b)
            if verb == "divide" and b != 0:
                return _fmt_dec(a / b)

    m = _SIMPLE_BIN_RE.match(stripped)
    if m:
        a, op, b = _to_dec(m.group(1)), m.group(2), _to_dec(m.group(3))
        if a is not None and b is not None:
            if op == "+":
                return _fmt_dec(a + b)
            if op == "-":
                return _fmt_dec(a - b)
            if op == "*":
                return _fmt_dec(a * b)
            if op == "/" and b != 0:
                return _fmt_dec(a / b)

    return None


# --------------------------------------------------------------------------- #
# Clause splitting, domain scoring, dependency & confidence
# --------------------------------------------------------------------------- #

_ISO_LOG_LINE_RE = re.compile(
    r"^\s*\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?(?=\s|$)",
    re.MULTILINE,
)
_FENCED_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)

_TASK_VERB_START_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:write|create|list|give|explain|summari[sz]e|describe|calculate|compute|"
    r"convert|translate|make|decide|check|find|count|generate|compose|draft|"
    r"outline|tell|show|build|sort|compare|another\s+that|one\s+that)\b",
    re.IGNORECASE,
)

# Lexicon patterns per Variant B spec
_DOMAIN_PATTERNS: dict[str, re.Pattern[str]] = {
    "code": re.compile(
        r"\b(?:function|python|javascript|sql|bash|regex|query|script|class|command)\b",
        re.IGNORECASE,
    ),
    "maths": re.compile(
        r"(?:\b(?:calculate|compute|percent|area)\b|%|"
        r"\bconvert\s+[+-]?\d[\d,]*(?:\.\d+)?\s+\w+|"
        r"\bhow\s+many\s+seconds\b)",
        re.IGNORECASE,
    ),
    "creative": re.compile(
        r"\b(?:poem|haiku|limerick|story|song|email(?!\s+address(?:es)?\b))\b",
        re.IGNORECASE,
    ),
    "list": re.compile(
        r"(?:\blist\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"the|common|all|some|every|pros|primary)\b|"
        r"\bgive\s+(?:me\s+)?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b|"
        r"\btips\b)",
        re.IGNORECASE,
    ),
    "explain": re.compile(
        r"\b(?:explain|summari[sz]e|describe|what\s+is|description\s+of)\b",
        re.IGNORECASE,
    ),
    "translate": re.compile(
        r"\btranslate\b",
        re.IGNORECASE,
    ),
}

_EMBEDDER_TYPE_MAP = {
    "code_generation": "code",
    "creative_writing": "creative",
    "summarization": "explain",
    "extraction": "list",
}

_ARTIFACT_PRODUCERS = re.compile(
    r"\b(?:story|poem|haiku|limerick|song|email|function|script|code|summary|"
    r"essay|list|plan|query|regex|water\s+cycle|pros\s+and\s+cons)\b",
    re.IGNORECASE,
)

_EXPLICIT_BACKREF_RE = re.compile(
    r"\b(?:in\s+it|into\s+it|of\s+it|about\s+it|for\s+it|adopt\s+it|decide\s+whether.*it|"
    r"translate\s+it|make\s+it\s+\w+|its\s+\w+|"
    r"the\s+above|that\s+one|them|"
    r"the\s+(?:story|poem|haiku|function|summary|email|list|essay|code)\s+(?:generated|above|you\s+wrote)|"
    r"moral\s+of\s+the\s+story|characters?\s+in\s+it|"
    r"subject\s+line|quiz\s+question)\b",
    re.IGNORECASE,
)

_LANG_NAME_RE = re.compile(
    r"\b(?:french|spanish|german|italian|portuguese|japanese|chinese|hindi|arabic|russian)\b",
    re.IGNORECASE,
)


def _has_shared_payload(prompt: str, classification: Any) -> bool:
    if classification is not None:
        if getattr(classification, "payload", ""):
            return True
        if any(getattr(c, "payload", "") for c in getattr(classification, "clauses", []) or []):
            return True
    if "{{LOG_" in prompt:
        return True
    if len(_ISO_LOG_LINE_RE.findall(prompt)) >= 2:
        return True
    if len(_FENCED_BLOCK_RE.findall(prompt)) >= 1 and len(prompt.splitlines()) >= 10:
        return True
    return False


def _split_clauses_b(prompt: str) -> tuple[list[str], int]:
    """Split prompt into clauses and count ambiguous connectors."""
    text = prompt.strip()
    if not text:
        return [], 0
    # Strip trailing/embedded fenced blocks before splitting
    text = _FENCED_BLOCK_RE.sub("", text).strip()

    ambiguous_connectors = 0
    # First split on strong boundaries: sentence ends, semicolons, explicit connectors,
    # or a comma directly followed by a task verb (", write a limerick", ", list ...")
    strong_re = re.compile(
        r"(?:[.!?]+\s+|\s*;\s*|\s*,\s*then\s+|\s+and\s+then\s+|\s+and\s+also\s+|\s*,\s*also\s+|"
        r"\s*,\s+(?=(?:write|create|list|give|explain|summari[sz]e|describe|calculate|compute|convert|translate|find|compose|draft)\b))",
        re.IGNORECASE,
    )
    raw_parts = [p.strip(" \t\r\n,.;:") for p in strong_re.split(text) if p.strip(" \t\r\n,.;:")]

    clauses: list[str] = []
    # Second pass: split on ", and " or " and " when RHS starts with a task verb or completion NP
    and_re = re.compile(r"\s*,?\s+\band\b\s+", re.IGNORECASE)
    for part in raw_parts:
        # Remove leading "Also," / "Also " cleanly so domain scoring sees the real verb
        cleaned_part = re.sub(r"^also\s*,?\s+", "", part, flags=re.IGNORECASE).strip()
        if not cleaned_part:
            continue
        pieces = and_re.split(cleaned_part)
        if len(pieces) == 1:
            clauses.append(cleaned_part)
            continue
        acc = pieces[0].strip()
        for nxt in pieces[1:]:
            nxt_clean = nxt.strip()
            if _TASK_VERB_START_RE.match(nxt_clean):
                # Check if connector before nxt was ", and " (slightly ambiguous) vs "and"
                ambiguous_connectors += 1
                clauses.append(acc)
                acc = nxt_clean
            else:
                acc = f"{acc} and {nxt_clean}"
        if acc.strip():
            clauses.append(acc.strip())

    # Merge bare trailing non-clause fragment like "Also" (already stripped above)
    return [c for c in clauses if c], ambiguous_connectors


def _score_lexicon(text: str) -> tuple[Optional[str], bool]:
    """Return (winning_domain, tied_or_empty)."""
    scores: dict[str, int] = {}
    for dom, pat in _DOMAIN_PATTERNS.items():
        hits = len(pat.findall(text))
        if hits > 0:
            scores[dom] = hits
    if not scores:
        return None, True
    # Special priority: explicit "translate" wins over "list", "maths" wins when solve_arithmetic hits
    if solve_arithmetic(text) is not None and "maths" in scores:
        return "maths", False
    # If clause starts with a strong creative verb/noun ("write a short thank-you email")
    max_score = max(scores.values())
    winners = [d for d, s in scores.items() if s == max_score]
    if len(winners) == 1:
        return winners[0], False
    # Tie-breaker within lexicon: code > maths > translate > creative > list > explain
    # Only if truly tied without obvious winner, signal tie so embedder can break it
    return None, True


def _embedder_tiebreak(clause_text: str, classification: Any) -> tuple[Optional[str], float]:
    """Look up MiniLM classification task_type + confidence for clause_text."""
    if classification is None:
        return None, 0.0
    cls_clauses = getattr(classification, "clauses", []) or []
    if not cls_clauses:
        return None, 0.0
    target_words = set(re.findall(r"[a-z0-9]+", clause_text.lower()))
    if not target_words:
        return None, 0.0
    best_clause = None
    best_overlap = 0.0
    for c in cls_clauses:
        cw = set(re.findall(r"[a-z0-9]+", getattr(c, "text", "").lower()))
        if not cw:
            continue
        overlap = len(target_words & cw) / max(1, min(len(target_words), len(cw)))
        if overlap > best_overlap:
            best_overlap = overlap
            best_clause = c
    if best_clause is None or best_overlap < 0.4:
        return None, 0.0
    raw_type = getattr(best_clause, "task_type", "unknown")
    mapped = _EMBEDDER_TYPE_MAP.get(raw_type)
    conf = min(float(getattr(best_clause, "confidence", 0.0)), 0.9)
    if mapped is None:
        return None, conf
    return mapped, conf


def _find_deps(clauses: list[str], domains: list[str]) -> tuple[list[list[int]], Optional[str]]:
    """Detect dependencies and special single-call patterns across clauses."""
    deps: list[list[int]] = []
    for idx in range(1, len(clauses)):
        cur = clauses[idx]
        cur_low = cur.lower()
        earlier = clauses[:idx]
        has_antecedent = any(_ARTIFACT_PRODUCERS.search(e) for e in earlier)

        # Skip self-contained "another function" / "another that ..." (NOT a dependency)
        if re.match(r"^(?:another|one)\s+that\b", cur_low):
            continue

        # 1. Explicit back-reference with earlier producer antecedent
        if has_antecedent and _EXPLICIT_BACKREF_RE.search(cur):
            deps.append([idx, idx - 1])
            continue

        # 2. Standalone "make <it/the X> <adj>" referring to earlier artifact
        if has_antecedent and re.search(
            r"\bmake\s+(?:it|the\s+(?:function|story|poem|haiku|email|summary|code))\s+\w+",
            cur_low,
        ):
            deps.append([idx, idx - 1])
            continue

        # 3. Direct standalone "it" pronoun referring to earlier clause object
        if has_antecedent and re.search(r"\b(?:explain|summarise|summarize|translate|rewrite|modify|improve|fix|extend|refine)\s+it\b", cur_low):
            deps.append([idx, idx - 1])
            continue

        # 4. "Write/give a one-line quiz question" right after explain/summary
        if re.search(r"\bquiz\s+question\b", cur_low) and any(d == "explain" for d in domains[:idx]):
            deps.append([idx, idx - 1])
            continue

        # 5. "subject line" right after email
        if re.search(r"\bsubject\s+line\b", cur_low) and any("email" in e.lower() for e in earlier):
            deps.append([idx, idx - 1])
            continue

    if deps:
        return deps, "dependent_clause"

    # Special non-split patterns:
    # (a) Overlapping sub-tasks: "Compare ... and decide ..."
    if len(clauses) == 2 and re.match(r"^compare\b", clauses[0], re.IGNORECASE) and re.match(r"^decide\b", clauses[1], re.IGNORECASE):
        return [], "overlapping_subtasks"

    # (b) Second clause illustrates first: "Explain what X is" + "give a ... example"
    if (
        len(clauses) == 2
        and domains[0] == "explain"
        and re.search(r"\bexample\b", clauses[1], re.IGNORECASE)
    ):
        return [], "second_clause_illustrates_first"

    return [], None


def _route_and_budget(text: str, domain: str) -> tuple[str, str, int]:
    """Return (difficulty, route, optional_max_tokens)."""
    low = text.lower()
    if domain == "maths":
        if solve_arithmetic(text) is not None:
            return "easy", "PYTHON", 64
        return "easy", "INT4", 120
    if domain == "code":
        return "hard", "INT8", 400
    if domain == "creative":
        if re.search(r"\b(?:poem|haiku|limerick|song)\b", low):
            return "hard", "INT8", 200
        if "story" in low:
            return "hard", "INT8", 400
        # email or other light creative
        return "easy", "INT4", 220
    if domain == "list":
        return "easy", "INT4", 120
    if domain in ("explain", "summary", "translate"):
        return "easy", "INT4", 150
    return "easy", "INT4", 150


def rules_plan(prompt: str, classification: Any = None) -> Optional[RulePlan]:
    """Produce a deterministic RulePlan with zero model calls."""
    if not prompt or not prompt.strip():
        return RulePlan(
            decision="single",
            clauses=[],
            deps=[],
            confidence=0.0,
            reason="fragment_no_context",
        )

    if _has_shared_payload(prompt, classification):
        return RulePlan(
            decision="single",
            clauses=[],
            deps=[],
            confidence=1.0,
            reason="shared_payload",
        )

    clauses_text, ambiguous_count = _split_clauses_b(prompt)
    if len(clauses_text) <= 1:
        only = clauses_text[0] if clauses_text else prompt.strip()
        if len(only.split()) <= 4 and re.search(r"\b(?:it|that|this|them)\b", only, re.IGNORECASE):
            return RulePlan(
                decision="single",
                clauses=[],
                deps=[],
                confidence=0.0,
                reason="fragment_no_context",
            )
        return RulePlan(
            decision="single",
            clauses=[],
            deps=[],
            confidence=1.0,
            reason="single_clause",
        )

    if len(clauses_text) > 4:
        return RulePlan(
            decision="single",
            clauses=[],
            deps=[],
            confidence=0.5,
            reason="too_many_clauses",
        )

    clause_plans: list[ClausePlan] = []
    domains: list[str] = []
    confidence = 1.0

    for idx, ctext in enumerate(clauses_text):
        dom, need_tie = _score_lexicon(ctext)
        signal = "lexicon"
        c_conf = 1.0

        # Completion NP ("another that checks...") inherits previous clause's domain
        if need_tie and idx > 0 and re.match(r"^(?:another|one)\s+that\b", ctext, re.IGNORECASE):
            prev_dom = domains[idx - 1]
            if prev_dom != "other":
                dom = prev_dom
                signal = "inherited"
                c_conf = 0.9
                need_tie = False

        if need_tie:
            emb_dom, emb_conf = _embedder_tiebreak(ctext, classification)
            if emb_dom is not None:
                dom = emb_dom
                signal = "embedder"
                c_conf = min(emb_conf, 0.9)
            else:
                dom = "other"
                signal = "none"
                c_conf = 0.2

        assert dom is not None
        difficulty, route, max_tok = _route_and_budget(ctext, dom)
        clause_plans.append(
            ClausePlan(
                text=ctext,
                type=dom,
                difficulty=difficulty,
                route=route,
                max_tokens=max_tok,
                signal=signal,
            )
        )
        domains.append(dom)
        confidence *= c_conf

    # Apply connector ambiguity penalty (reduce by 0.2 per ambiguous connector)
    confidence = max(0.0, confidence - 0.2 * ambiguous_count)

    # Check explicit dependencies / overlapping / illustrative patterns
    deps, dep_reason = _find_deps(clauses_text, domains)
    if dep_reason is not None:
        return RulePlan(
            decision="single",
            clauses=clause_plans,
            deps=deps,
            confidence=round(confidence, 4),
            reason=dep_reason,
        )

    # Check every clause has a known domain
    if any(d == "other" for d in domains):
        return RulePlan(
            decision="single",
            clauses=clause_plans,
            deps=[],
            confidence=round(min(confidence, 0.5), 4),
            reason="low_confidence",
        )

    # Same-domain non-code check (including language-only pair like translate + German greetings)
    all_code = all(d == "code" for d in domains)
    is_lang_pair = (
        "translate" in domains
        and all(d in {"translate", "list"} for d in domains)
        and all(_LANG_NAME_RE.search(c) for c in clauses_text)
    )
    if (len(set(domains)) < 2 and not all_code) or is_lang_pair:
        return RulePlan(
            decision="single",
            clauses=clause_plans,
            deps=[],
            confidence=round(confidence, 4),
            reason="same_domain",
        )

    if confidence < 0.6:
        return RulePlan(
            decision="single",
            clauses=clause_plans,
            deps=[],
            confidence=round(confidence, 4),
            reason="low_confidence",
        )

    return RulePlan(
        decision="split",
        clauses=clause_plans,
        deps=[],
        confidence=round(confidence, 4),
        reason="independent_clauses_different_domains",
    )


# --------------------------------------------------------------------------- #
# Template B (render_join) — deterministic, idempotent, zero model calls
# --------------------------------------------------------------------------- #

_TYPE_LABELS = {
    "code": "Code",
    "maths": "Calculation",
    "creative": "Creative writing",
    "list": "List",
    "explain": "Explanation",
    "summary": "Explanation",
    "translate": "Translation",
    "other": "Other",
}

_LEADING_TASK_VERB_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+|also\s*,?\s*)?"
    r"(?:write|create|list|give\s+me|give|explain|summari[sz]e|describe|"
    r"calculate|compute|convert|translate|find|count|generate|compose|draft|"
    r"outline|tell\s+me|show\s+me|build)\s+",
    re.IGNORECASE,
)

_FILLER_OPENER_RE = re.compile(
    r"^\s*(?:(?:certainly|sure|of\s+course|absolutely|gladly)[!.,:]*\s*|"
    r"(?:here(?:'s|\s+is|\s+are)[^:\n]*[:.]\s*))",
    re.IGNORECASE,
)
_TRAILING_OFFER_RE = re.compile(
    r"\s*(?:let\s+me\s+know[^\n]*|i\s+hope\s+this\s+helps[^\n]*|feel\s+free\s+to\s+ask[^\n]*)$",
    re.IGNORECASE,
)


def _short_clause_label(clause_text: str, max_words: int = 8) -> str:
    short = _LEADING_TASK_VERB_RE.sub("", clause_text.strip()).strip(" .,:;")
    if not short:
        short = clause_text.strip(" .,:;")
    words = short.split()
    return " ".join(words[:max_words])


def _detect_code_lang(clause_text: str) -> str:
    low = clause_text.lower()
    if "python" in low:
        return "python"
    if "javascript" in low or "js " in low:
        return "javascript"
    if "sql" in low:
        return "sql"
    if "bash" in low or "shell" in low:
        return "bash"
    return ""


def _clean_expression(clause_text: str) -> str:
    expr = _LEADING_TASK_VERB_RE.sub("", clause_text.strip()).strip(" .,:;?")
    return expr or clause_text.strip(" .,:;?")


def _cleanup_leaf(clause: ClausePlan, raw_output: str, heading: str) -> str:
    original = (raw_output or "").strip()
    if clause.get("route") == "PYTHON":
        expr = _clean_expression(clause["text"])
        if "=" in original and original.lower().startswith(expr.lower()[:12]):
            return original
        val = original if original else (solve_arithmetic(clause["text"]) or "")
        return f"{expr} = {val}".strip() if val else original

    text = original
    lines = [ln.rstrip() for ln in text.splitlines()]
    heading_low = heading.lstrip("# ").strip().lower()
    short_low = _short_clause_label(clause["text"]).lower()

    # Iteratively strip leading filler, duplicate title lines, and blank lines (idempotent)
    for _ in range(5):
        while lines and not lines[0].strip():
            lines.pop(0)
        if not lines:
            break
        first_norm = lines[0].lstrip("#* ").rstrip("*: ").strip().lower()
        if first_norm and (
            first_norm == heading_low
            or first_norm == short_low
            or first_norm == clause["text"].strip().lower()
        ):
            lines.pop(0)
            continue
        joined = "\n".join(lines)
        stripped = _FILLER_OPENER_RE.sub("", joined).lstrip()
        if stripped != joined:
            lines = [ln.rstrip() for ln in stripped.splitlines()]
            continue
        break

    # Strip trailing polite offers
    while lines and _TRAILING_OFFER_RE.match(lines[-1]):
        lines.pop()

    # Strip surrounding blank lines
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    cleaned = "\n".join(lines).strip()
    if not cleaned:
        cleaned = original

    # Ensure code leaves are fenced
    if clause.get("type") == "code" and "```" not in cleaned:
        lang = _detect_code_lang(clause["text"])
        cleaned = f"```{lang}\n{cleaned}\n```"

    return cleaned


def render_join(plan: RulePlan, leaf_outputs: list[str]) -> str:
    """Deterministically join leaf outputs using Template B (idempotent, no LLM)."""
    clauses = plan["clauses"]
    n = len(clauses)
    sections = [f"Here are the answers to your {n} requests."]
    for idx, clause in enumerate(clauses, start=1):
        raw = leaf_outputs[idx - 1] if idx - 1 < len(leaf_outputs) else ""
        label = _TYPE_LABELS.get(clause["type"], "Other")
        short = _short_clause_label(clause["text"])
        heading = f"### {idx}. {label}: {short}"
        body = _cleanup_leaf(clause, raw, heading)
        sections.append(f"{heading}\n\n{body}")
    return "\n\n---\n\n".join(sections)

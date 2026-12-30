"""Rule-based planner Variant B (broader, hybrid lexicon + embedder tie-break).

Implements the shared Variant A/B interface:
  - rules_plan(prompt: str, classification) -> Optional[RulePlan]
  - solve_arithmetic(text: str) -> Optional[str]
  - render_join(plan: RulePlan, leaf_outputs: list[str]) -> str

Zero LLM calls inside rules_plan or render_join. Safe arithmetic parser only (no eval).
"""
from __future__ import annotations

import math
import os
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
    leaf_text: str  # optional expanded text sent to leaf (ROUGE_PLAN_ELLIPSIS=1)
    expanded_from: str  # optional antecedent clause text
    check_failed: bool  # optional flag when leaf failed checks after retry


def _flag_on(name: str) -> bool:
    raw = os.getenv(name)
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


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
    r"outline|plan|evaluate|assess|analy[sz]e|recommend|add|tell|show|build|sort|"
    r"compare|multiply|subtract|divide|another\s+that|one\s+that)\b",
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


_BULLET_LINE_RE = re.compile(r"^\s*[-*•]\s+\S+", re.MULTILINE)
_JSON_OBJECT_PAYLOAD_RE = re.compile(r"[\{\[][\s\S]*\"[^\"]+\"\s*:\s*[\s\S]*\"[^\"]+\"\s*:\s*[\s\S]*[\}\]]")
_CSV_LINE_RE = re.compile(r"^[^,\n]+,[^,\n]+,[^,\n]+", re.MULTILINE)
_INLINE_VERB_START_RE = re.compile(
    r"^(?:write|create|make|build|generate|draw|give|list|show|add|outline|plan|draft|compose|find|calculate|compute)\b",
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
    if _flag_on("ROUGE_PLAN_DAG_DEPS"):
        if len(_BULLET_LINE_RE.findall(prompt)) >= 3:
            return True
        if _JSON_OBJECT_PAYLOAD_RE.search(prompt) and (
            "\n" in prompt or re.search(r"\b(?:payload|json|object|record|data|given\s+this)\b", prompt, re.IGNORECASE)
        ):
            return True
        if ":\n" in prompt and len(_CSV_LINE_RE.findall(prompt.split(":\n", 1)[1])) >= 3:
            return True
    return False


def _split_clauses_b(prompt: str) -> tuple[list[str], int]:
    """Split prompt into clauses and count ambiguous connectors."""
    text = prompt.strip()
    if not text:
        return [], 0
    # Strip trailing/embedded fenced blocks before splitting
    text = _FENCED_BLOCK_RE.sub("", text).strip()
    if _flag_on("ROUGE_PLAN_DAG_DEPS"):
        text = re.sub(r"^(?:hey|hi|hello)\s*,?\s*(?:can|could)\s+(?:you|u)\s+", "", text, flags=re.IGNORECASE).strip()

    ambiguous_connectors = 0
    # First split on strong boundaries: sentence ends, semicolons, explicit connectors,
    # or a comma directly followed by a task verb (", write a limerick", ", list ...", ", make a table ...")
    comma_verbs = (
        r"write|create|list|give|explain|summari[sz]e|describe|calculate|compute|"
        r"convert|translate|find|compose|draft|outline|plan|evaluate|recommend|"
        r"make\s+(?:a|an|the)\s+(?:table|list|chart|plan|schedule|diagram)|"
        r"add\s+(?:a|an|unit|\d+)"
        if _flag_on("ROUGE_PLAN_DAG_DEPS")
        else r"write|create|list|give|explain|summari[sz]e|describe|calculate|compute|convert|translate|find|compose|draft"
    )
    strong_re = re.compile(
        rf"(?:[.!?]+\s+|\s*;\s*|\s*,\s*then\s+|\s+and\s+then\s+|\s+and\s+also\s+|\s*,\s*also\s+|"
        rf"\s*,\s+(?=(?:{comma_verbs})\b))",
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


_DEPS_EXTRA_DOMAINS: dict[str, re.Pattern[str]] = {
    "code": re.compile(
        r"\b(?:dockerfile|docker|yaml|yml|json|toml|xml|html|css|fastapi|flask|django|"
        r"pytest|unittest|unit\s+tests?|pydantic|postgresql|postgres|mysql|sqlite|"
        r"mongodb|terraform|nginx|snippet|manifest|schema|horizontalpodautoscaler|"
        r"api\s+endpoint|code)\b",
        re.IGNORECASE,
    ),
    "maths": re.compile(r"\b(?:multiply|add(?=\s+\d)|subtract|divide|total\s+cost|catering\s+cost)\b", re.IGNORECASE),
    "creative": re.compile(
        r"\b(?:draft|message|letter|cover\s+letter|bug\s+report|itinerary|recipe|workout|"
        r"blog(?:\s+post)?|article|essay|newsletter|press\s+release|announcement|"
        r"release\s+note|headline|tagline|slogan|caption|bio|outline|pitch|startup|"
        r"proposal|schedule|plan(?!ning\b)|reminder|welcome\s+email|status\s+update)\b",
        re.IGNORECASE,
    ),
    "list": re.compile(
        r"\b(?:characters?|cast|suspects?|villains?|clues?|ingredients?|agenda|"
        r"action\s+items?|risks?|mitigations?|checks?|tasks?|factors?|foods?|"
        r"benefits?|challenges?|milestones?|table|sorting\s+algorithms?)\b",
        re.IGNORECASE,
    ),
    "explain": re.compile(
        r"\b(?:summary|overview|analogy|moral|theme|subject\s+line|quiz\s+question|"
        r"evaluate|assess|analy[sz]e|recommend|compare|pros\s+and\s+cons|trade-?offs?|"
        r"decide\s+whether|which\s+one|more\s+formal|differ\s+from|difference|handles?)\b",
        re.IGNORECASE,
    ),
}

_DEPENDENT_REFINEMENT_RE = re.compile(
    r"\bmake\s+(?:it|the\s+(?:function|story|poem|haiku|email|summary|code))\s+(?:recursive|iterative|faster|shorter|longer|async|simpler|cleaner|thread[- ]safe)\b",
    re.IGNORECASE,
)


def _score_lexicon(text: str) -> tuple[Optional[str], bool]:
    """Return (winning_domain, tied_or_empty)."""
    scores: dict[str, int] = {}
    for dom, pat in _DOMAIN_PATTERNS.items():
        hits = len(pat.findall(text))
        if hits > 0:
            scores[dom] = hits
    if _flag_on("ROUGE_PLAN_DAG_DEPS"):
        for dom, pat in _DEPS_EXTRA_DOMAINS.items():
            hits = len(pat.findall(text))
            if hits > 0:
                scores[dom] = scores.get(dom, 0) + hits
        if solve_arithmetic(text) is not None:
            return "maths", False
        # High-precision intent overrides for common real-world phrasing:
        # - "quiz question" / "subject line" / "2-sentence summary for slack" -> explain
        if re.search(r"\b(?:quiz\s+question|subject\s+line|moral)\b", text, re.IGNORECASE):
            return "explain", False
        if re.search(r"\bsummary\b", text, re.IGNORECASE) and not re.search(r"\b(?:story|poem|haiku|email)\b", text, re.IGNORECASE):
            return "explain", False
        # - explicit table request always wins over generic nouns inside column list
        if is_table_clause(text):
            return "list", False
        # - "headline/tagline/slogan" over generic words
        if re.search(r"\b(?:headline|tagline|slogan)\b", text, re.IGNORECASE):
            return "creative", False
        # - "sorting algorithms" / "list 3 ..." should be list unless code snippet requested
        if re.search(r"\blist\s+(?:\d+|the|\w+)\b", text, re.IGNORECASE) and not re.search(
            r"\b(?:write|create|build|add)\s+(?:a\s+)?(?:python|javascript|sql|bash|yaml|dockerfile|pydantic|unit\s+tests?)\b",
            text,
            re.IGNORECASE,
        ):
            if re.search(r"\b(?:algorithms?|suspects?|risks?|checks?|tasks?|factors?|foods?|items?|questions?|characters?|ingredients?)\b", text, re.IGNORECASE):
                return "list", False
    if not scores:
        return None, True
    # Special priority: explicit "translate" wins over "list", "maths" wins when solve_arithmetic hits
    if solve_arithmetic(text) is not None and "maths" in scores:
        return "maths", False
    max_score = max(scores.values())
    winners = [d for d, s in scores.items() if s == max_score]
    if len(winners) == 1:
        return winners[0], False
    # When ROUGE_PLAN_DAG_DEPS=1 break domain ties cleanly for known priority order
    if _flag_on("ROUGE_PLAN_DAG_DEPS"):
        for pref in ("code", "maths", "translate", "list", "explain", "creative"):
            if pref in winners:
                return pref, False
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


_DEPS_ARTIFACT_PRODUCERS = re.compile(
    r"\b(?:story|poem|haiku|limerick|song|email|function|script|code|summary|"
    r"essay|list|plan|query|regex|water\s+cycle|pros\s+and\s+cons|"
    r"announcement|release\s+note|article|blog(?:\s+post)?|post|draft|pitch|"
    r"startup(?:\s+idea)?|idea|proposal|schedule|outline|recipe|workout|itinerary|bug\s+report)\b",
    re.IGNORECASE,
)

_DEPS_SAME_REF_RE = re.compile(
    r"\b(?:(?:that|this|the)\s+same\s+(?:function|class|script|query|code|model|schema|snippet|story|poem|list|plan|email|table|report|draft|idea|post|article|announcement)|"
    r"(?:that|this)\s+(?:function|class|script|query|code|model|schema|snippet|story|poem|email|report|draft|idea|post|article|announcement)|"
    r"(?:for|from|of|about|on|using)\s+(?:that|this)(?:\s+same)?\b)",
    re.IGNORECASE,
)

_OVERLAPPING_DECISION_RE = re.compile(
    r"\b(?:evaluate|decide|determine|assess)\s+whether\b|\bshould\b.*\bor\b",
    re.IGNORECASE,
)


def _find_deps(clauses: list[str], domains: list[str]) -> tuple[list[list[int]], Optional[str]]:
    """Detect dependencies and special single-call patterns across clauses."""
    deps: list[list[int]] = []
    deps_on = _flag_on("ROUGE_PLAN_DAG_DEPS")

    # Early check for tightly coupled evaluation/tradeoff/recommendation prompts
    if deps_on and len(clauses) >= 2:
        first_is_eval = bool(_OVERLAPPING_DECISION_RE.search(clauses[0]))
        later_recommends = any(re.search(r"\b(?:recommend\s+one|decide\s+which|which\s+is\s+better|pick\s+one)\b", c, re.IGNORECASE) for c in clauses[1:])
        if first_is_eval and later_recommends:
            return [], "overlapping_subtasks"

    for idx in range(1, len(clauses)):
        cur = clauses[idx]
        cur_low = cur.lower()
        earlier = clauses[:idx]
        producer_re = _DEPS_ARTIFACT_PRODUCERS if deps_on else _ARTIFACT_PRODUCERS
        has_antecedent = any(producer_re.search(e) for e in earlier)

        # Skip self-contained "another function" / "another that ..." (NOT a dependency)
        if re.match(r"^(?:another|one)\s+that\b", cur_low):
            continue

        # 0. Under ROUGE_PLAN_DAG_DEPS=1, catch "for that same function", "unit tests ... for that",
        #    "headline for it" (linking back to the ORIGINAL producer, not an intermediate translation!)
        if deps_on:
            if re.search(r"\b(?:headline|tagline|slogan|title|caption)\b", cur_low):
                orig_idx = next(
                    (
                        i for i, e in enumerate(earlier)
                        if domains[i] in {"creative", "explain"} and domains[i] != "translate"
                        and producer_re.search(e)
                    ),
                    None,
                )
                if orig_idx is not None:
                    deps.append([idx, orig_idx])
                    continue
            if re.search(r"\b(?:unit\s+tests?|pytest|unittest)\b", cur_low) or _DEPS_SAME_REF_RE.search(cur):
                code_match = next(
                    (i for i in range(idx - 1, -1, -1) if domains[i] == "code"),
                    None,
                )
                if code_match is not None and (
                    re.search(r"\b(?:function|class|script|query|code|model|schema|snippet|unit\s+tests?|pytest|unittest)\b", cur_low)
                ):
                    deps.append([idx, code_match])
                    continue
                if has_antecedent and _DEPS_SAME_REF_RE.search(cur):
                    # Link to the nearest non-translation producer
                    prod_idx = next(
                        (i for i in range(idx - 1, -1, -1) if domains[i] != "translate" and producer_re.search(earlier[i])),
                        idx - 1,
                    )
                    deps.append([idx, prod_idx])
                    continue

        # 1. Explicit back-reference with earlier producer antecedent
        if has_antecedent and _EXPLICIT_BACKREF_RE.search(cur):
            if deps_on:
                # Prefer the original non-translation producer when multiple precede
                non_tr = [i for i, d in enumerate(domains[:idx]) if d != "translate" and producer_re.search(earlier[i])]
                src_i = non_tr[-1] if non_tr else idx - 1
                # Special case: "translate it" links to the original text producer (already src_i)
                deps.append([idx, src_i])
            else:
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

        # 6. Under ROUGE_PLAN_DAG_DEPS=1, link semantic follow-ups to their real producers
        if deps_on:
            # Handle table clauses FIRST so "table mapping each risk..." links to both root AND list
            if is_table_clause(cur) and any(
                re.search(r"\b(?:recipe|workout|itinerary|plan|story|idea|startup|pitch|proposal|outline|risks?|list)\b", e, re.IGNORECASE) for e in earlier
            ):
                list_i = next(
                    (i for i in range(idx - 1, -1, -1) if domains[i] == "list" and not is_table_clause(earlier[i])),
                    None,
                )
                root_i = next(
                    (i for i, e in enumerate(earlier) if re.search(r"\b(?:recipe|workout|itinerary|plan|story|idea|startup|pitch|proposal|outline)\b", e, re.IGNORECASE)),
                    None,
                )
                if root_i is not None:
                    deps.append([idx, root_i])
                if list_i is not None and list_i != root_i:
                    deps.append([idx, list_i])
                if root_i is None and list_i is None:
                    deps.append([idx, idx - 1])
                continue
            if re.search(r"\b(?:characters?|cast|moral|suspects?|villains?|protagonists?|antagonists?|clues?)\b", cur_low) and any(
                re.search(r"\bstory\b", e, re.IGNORECASE) for e in earlier
            ):
                story_i = next(i for i, e in enumerate(earlier) if re.search(r"\bstory\b", e, re.IGNORECASE))
                deps.append([idx, story_i])
                continue
            if re.search(r"\btheme\b", cur_low) and any(
                re.search(r"\b(?:poem|story|essay)\b", e, re.IGNORECASE) for e in earlier
            ):
                src_i = next(i for i, e in enumerate(earlier) if re.search(r"\b(?:poem|story|essay)\b", e, re.IGNORECASE))
                deps.append([idx, src_i])
                continue
            # Idea/startup/pitch/proposal/plan -> risks/challenges/benefits/milestones
            if re.search(r"\b(?:risks?|challenges?|benefits?|milestones?|drawbacks?|pros|cons)\b", cur_low) and any(
                re.search(r"\b(?:idea|startup|pitch|proposal|plan|outline|project)\b", e, re.IGNORECASE) for e in earlier
            ):
                src_i = next(i for i, e in enumerate(earlier) if re.search(r"\b(?:idea|startup|pitch|proposal|plan|outline|project)\b", e, re.IGNORECASE))
                deps.append([idx, src_i])
                continue
            # Cross-clause context: code -> "how/why it ...", maths -> customer/discount message,
            # email/meeting -> agenda, translate -> "which one / more formal"
            if re.search(r"\b(?:how|why)\s+it\b", cur_low) and any(d == "code" for d in domains[:idx]):
                src_i = next(i for i, d in enumerate(domains[:idx]) if d == "code")
                deps.append([idx, src_i])
                continue
            if re.search(r"\b(?:total\s+cost|catering\s+cost|per\s+person|per\s+day|per\s+unit)\b", cur_low) and domains[idx] == "maths":
                cnt_i = next(
                    (i for i, e in enumerate(earlier) if re.search(r"\b\d+\s+(?:people|guests|attendees|users|members|days|nights|items|hours)\b", e, re.IGNORECASE)),
                    None,
                )
                if cnt_i is not None:
                    deps.append([idx, cnt_i])
                    continue
            if re.search(r"\b(?:discount|final\s+price|customer|total\s+amount|telling\s+the)\b", cur_low) and any(d == "maths" for d in domains[:idx]):
                src_i = next(i for i, d in enumerate(domains[:idx]) if d == "maths")
                deps.append([idx, src_i])
                continue
            if re.search(r"\b(?:reminder|slack)\b", cur_low) and any(
                re.search(r"\b(?:schedule|offsite|meeting|event|plan|itinerary|cost|catering)\b", e, re.IGNORECASE) for e in earlier
            ):
                src_i = next(
                    i for i, e in enumerate(earlier)
                    if re.search(r"\b(?:schedule|offsite|meeting|event|plan|itinerary)\b", e, re.IGNORECASE)
                )
                deps.append([idx, src_i])
                math_i = next((i for i, d in enumerate(domains[:idx]) if d == "maths"), None)
                if math_i is not None and math_i != src_i:
                    deps.append([idx, math_i])
                continue
            if re.search(r"\bagenda\b", cur_low) and any(re.search(r"\b(?:email|meeting|review|sprint)\b", e, re.IGNORECASE) for e in earlier):
                src_i = next(i for i, e in enumerate(earlier) if re.search(r"\b(?:email|meeting|review|sprint)\b", e, re.IGNORECASE))
                deps.append([idx, src_i])
                continue
            if re.search(r"\b(?:which\s+one|more\s+formal|compare\s+them)\b", cur_low) and any(d == "translate" for d in domains[:idx]):
                src_i = next(i for i, d in enumerate(domains[:idx]) if d == "translate")
                deps.append([idx, src_i])
                continue
            if re.search(r"\bingredients?\b", cur_low) and any(
                re.search(r"\b(?:recipe|plan)\b", e, re.IGNORECASE) for e in earlier
            ):
                src_i = next(
                    (i for i, e in enumerate(earlier) if re.search(r"\b(?:recipe|plan)\b", e, re.IGNORECASE)),
                    idx - 1,
                )
                deps.append([idx, src_i])
                continue
            if re.search(r"\btips?\b", cur_low) and any(
                re.search(r"\b(?:study\s+plan|plan|schedule|workout|itinerary)\b", e, re.IGNORECASE) for e in earlier
            ):
                src_i = next(
                    i for i, e in enumerate(earlier)
                    if re.search(r"\b(?:study\s+plan|plan|schedule|workout|itinerary)\b", e, re.IGNORECASE)
                )
                deps.append([idx, src_i])
                continue
            if re.search(r"\b(?:summary|slack)\b", cur_low) and any(
                re.search(r"\b(?:bug\s+report|incident|report|email|notes)\b", e, re.IGNORECASE) for e in earlier
            ):
                src_i = next(
                    i for i, e in enumerate(earlier)
                    if re.search(r"\b(?:bug\s+report|incident|report|email|notes)\b", e, re.IGNORECASE)
                )
                deps.append([idx, src_i])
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


_SQL_DB_TABLE_RE = re.compile(
    r"\b(?:sql|postgres(?:ql)?|mysql|sqlite|database|db|query|select|insert|update|delete|drop|alter|join)\b",
    re.IGNORECASE,
)


def is_table_clause(text: str) -> bool:
    """True when a clause requests a Markdown/structured output table (not a SQL DB table)."""
    t = text or ""
    if not re.search(r"\btable\b", t, re.IGNORECASE):
        return False
    if _SQL_DB_TABLE_RE.search(t) and not re.search(
        r"\b(?:markdown\s+table|(?:make|create|draw|build|render|format|show)\s+(?:a|an|the)\s+table)\b",
        t,
        re.IGNORECASE,
    ):
        return False
    return True


def _has_table_dependent(clauses: list[ClausePlan], deps: list[list[int]], producer_idx: int) -> bool:
    for pair in deps or []:
        if len(pair) == 2 and int(pair[1]) == producer_idx and 0 <= int(pair[0]) < len(clauses):
            if is_table_clause(clauses[int(pair[0])]["text"]):
                return True
    return False


def _extract_example_attrs(text: str) -> str:
    m = re.search(r"\bsuch\s+as\s+([^.;]+)", text or "", re.IGNORECASE)
    if not m:
        return ""
    cleaned = re.sub(r",?\s*etc\.?$", "", m.group(1), flags=re.IGNORECASE).strip(" ,.")
    return cleaned


_LENGTH_WORD_RE = re.compile(
    r"\b(\d[\d,]*|\w+)[\s-]+words?\b",
    re.IGNORECASE,
)
_CEILING_WORD_RE = re.compile(
    r"\b(?:at\s+most|under|max(?:imum)?|no\s+more\s+than|up\s+to|within|less\s+than)\s+"
    r"(\d[\d,]*(?:\s+words?)?|\w+\s+words?)\b",
    re.IGNORECASE,
)
_LENGTH_PARA_RE = re.compile(r"\b(\d[\d,]*)[\s-]+paragraphs?\b", re.IGNORECASE)
_LENGTH_PAGE_RE = re.compile(r"\b(\d[\d,]*)[\s-]+pages?\b", re.IGNORECASE)
_LENGTH_BIG_ITEMS_RE = re.compile(
    r"\b(\d[\d,]*)[\s-]+(?:\w+[\s-]+)?(?:items?|tips?|questions?|bullets?|steps?|lines?|examples?|points?)\b",
    re.IGNORECASE,
)


def has_explicit_length(text: str) -> bool:
    """True when the user explicitly requests a word/paragraph/page/sentence/line length."""
    return bool(
        re.search(
            r"\b(?:\d[\d,]*|one|two|three|four|five|six|seven|eight|nine|ten|"
            r"eleven|twelve|fifteen|twenty)[\s-]+(?:words?|paragraphs?|pages?|sentences?|lines?)\b",
            text or "",
            re.IGNORECASE,
        )
    )


def dynamic_max_tokens(text: str, base_cap: int = 1024, max_cap: int = 4096) -> int:
    """Compute a fair output token ceiling matching explicit user length targets.

    Shared by both Normal INT8 and Middleware when ROUGE_EQUAL_CAPS=1.
    Always returns at least `base_cap` and never exceeds `max_cap`.
    """
    needed = base_cap
    if not text:
        return needed
    for m in _LENGTH_WORD_RE.finditer(text):
        raw = m.group(1).replace(",", "")
        n = int(raw) if raw.isdigit() else _WORD_NUMS.get(raw.lower(), 0)
        if n > 0:
            needed = max(needed, int(n * 1.5) + 128)
    for m in _LENGTH_PARA_RE.finditer(text):
        n = int(m.group(1).replace(",", ""))
        if n > 0:
            needed = max(needed, n * 180 + 128)
    for m in _LENGTH_PAGE_RE.finditer(text):
        n = int(m.group(1).replace(",", ""))
        if n > 0:
            needed = max(needed, n * 500 + 128)
    for m in _LENGTH_BIG_ITEMS_RE.finditer(text):
        n = int(m.group(1).replace(",", ""))
        if n >= 10:
            needed = max(needed, n * 45 + 128)
    return min(needed, max_cap)


def downstream_requirements_hint(
    clauses: list[ClausePlan], deps: list[list[int]], producer_idx: int
) -> str:
    """Tell a root producer leaf what concrete details downstream table/feature leaves need."""
    dependents: list[str] = []
    seen_idx: set[int] = set()
    for pair in deps or []:
        if len(pair) != 2:
            continue
        later, earlier = int(pair[0]), int(pair[1])
        if earlier == producer_idx and later not in seen_idx and 0 <= later < len(clauses):
            seen_idx.add(later)
            dependents.append(clauses[later]["text"].strip())
    if not dependents:
        return ""
    # Only inject the structural-detail constraint when a downstream leaf builds a table
    # or extracts explicit attributes (simple list/moral/quiz DAGs stay compact).
    table_deps = [d for d in dependents if is_table_clause(d)]
    if not table_deps:
        # Even without a table, if a downstream leaf asks for plural characters/cast,
        # tell the story producer so it does not default to a solo protagonist.
        asks_plural_chars = any(
            re.search(r"\b(?:characters|cast|people|members)\b", d, re.IGNORECASE)
            for d in dependents
        )
        producer_text = clauses[producer_idx]["text"]
        already_counted = bool(
            re.search(r"\b(?:of\s+\d+|\d+\s+(?:members?|characters?|friends?|siblings?))\b", producer_text, re.IGNORECASE)
        )
        if asks_plural_chars and not already_counted:
            return "Requirements: Feature 3 distinct named characters in the story. Do NOT write the character list or moral after the story."
        return ""
    attrs = ""
    for td in table_deps:
        cand = _extract_example_attrs(td)
        if cand:
            attrs = cand
            break
    attr_clause = (
        f"explicitly mentioning each character's {attrs}"
        if attrs
        else f"explicitly covering every detail needed for: {'; '.join(table_deps)}"
    )
    # Note: in creative/table check, don't ask for "3 named characters" unless characters are requested
    has_chars = any(re.search(r"\b(?:characters?|cast|people|members?)\b", td, re.IGNORECASE) for td in table_deps)
    if not has_chars:
        return (
            f"Include concrete details needed for these follow-up tasks directly in your response "
            f"(do NOT output the follow-up table itself): {'; '.join(table_deps)}."
        )
    producer_text = clauses[producer_idx]["text"]
    length_clause = (
        "following the requested length closely"
        if has_explicit_length(producer_text)
        else "180-260 words"
    )
    return (
        f"Requirements: Write a complete story ({length_clause}) with a clear beginning, climb/climax, and ending. "
        f"Feature 3 distinct named characters (introduced together in the opening paragraph), "
        f"{attr_clause}. Do NOT write any list, table, or moral after the story."
    )


def _route_and_budget(text: str, domain: str) -> tuple[str, str, int]:
    """Return (difficulty, route, optional_max_tokens)."""
    low = text.lower()
    slim = _flag_on("ROUGE_PLAN_SLIM")
    equal_caps = _flag_on("ROUGE_EQUAL_CAPS")
    eq_mt = dynamic_max_tokens(text, 1024) if equal_caps else None
    if slim and is_table_clause(text):
        return "hard", "INT8", eq_mt if eq_mt is not None else 192
    if domain == "maths":
        if solve_arithmetic(text) is not None:
            return "easy", "PYTHON", 64
        return "easy", "INT4", eq_mt if eq_mt is not None else (96 if slim else 120)
    if domain == "code":
        if slim and "regex" in low:
            return "hard", "INT8", eq_mt if eq_mt is not None else 64
        return "hard", "INT8", eq_mt if eq_mt is not None else (320 if slim else 400)
    if slim and re.search(r"\b(?:one[\s-]+line|moral|subject\s+line|quiz\s+question)\b", low):
        return "easy", "INT4", eq_mt if eq_mt is not None else 64
    if domain == "creative":
        if re.search(r"\b(?:haiku|limerick)\b", low):
            return "hard", "INT8", eq_mt if eq_mt is not None else (80 if slim else 200)
        if re.search(r"\b(?:poem|song)\b", low):
            return "hard", "INT8", eq_mt if eq_mt is not None else (160 if slim else 200)
        if "story" in low or "blog" in low or "article" in low or "essay" in low:
            return "hard", "INT8", eq_mt if eq_mt is not None else (450 if slim else 400)
        if slim and re.search(r"\b(?:workout|recipe|schedule|plan|outline|pitch)\b", low):
            return "hard", "INT8", eq_mt if eq_mt is not None else 280
        if slim and re.search(r"\b(?:headline|tagline|slogan)\b", low):
            return "easy", "INT4", eq_mt if eq_mt is not None else 64
        if slim and re.search(r"\b(?:discount|customer)\b", low):
            return "hard", "INT8", eq_mt if eq_mt is not None else 120
        if slim and re.search(r"\b(?:bug\s+report|itinerary)\b", low):
            return "easy", "INT4", eq_mt if eq_mt is not None else 240
        # email or other light creative
        return "easy", "INT4", eq_mt if eq_mt is not None else (160 if slim else 220)
    if domain == "list":
        return "easy", "INT4", eq_mt if eq_mt is not None else (96 if slim else 120)
    if domain == "translate":
        if _flag_on("ROUGE_PLAN_DAG_DEPS"):
            return "hard", "INT8", eq_mt if eq_mt is not None else (80 if slim else 150)
        return "easy", "INT4", eq_mt if eq_mt is not None else (80 if slim else 150)
    if domain in ("explain", "summary"):
        if slim and re.search(r"\b(?:one[\s-]+line|subject\s+line|quiz\s+question|moral)\b", low):
            return "easy", "INT4", eq_mt if eq_mt is not None else 64
        if _flag_on("ROUGE_PLAN_DAG_DEPS") and slim and re.search(
            r"\b(?:differ\s+from|difference|vs\.?|compare|more\s+formal|which\s+one|handles?)\b", low
        ):
            return "hard", "INT8", eq_mt if eq_mt is not None else 120
        return "easy", "INT4", eq_mt if eq_mt is not None else (120 if slim else 150)
    return "easy", "INT4", eq_mt if eq_mt is not None else (120 if slim else 150)


def topo_order(n_clauses: int, deps: list[list[int]]) -> list[int]:
    """Return a deterministic topological order of clause indices [0..n-1]."""
    prereqs: dict[int, set[int]] = {i: set() for i in range(n_clauses)}
    for pair in deps or []:
        if len(pair) == 2:
            later, earlier = int(pair[0]), int(pair[1])
            if 0 <= later < n_clauses and 0 <= earlier < n_clauses and later != earlier:
                prereqs[later].add(earlier)
    order: list[int] = []
    remaining = set(range(n_clauses))
    while remaining:
        ready = sorted(i for i in remaining if not (prereqs[i] & remaining))
        if not ready:
            # Cycle fallback: preserve original index order
            order.extend(sorted(remaining))
            break
        nxt = ready[0]
        order.append(nxt)
        remaining.remove(nxt)
    return order


def slim_leaf_system_prompt(clause_type: str, clause_text: str = "") -> str:
    """Compact zero-fluff system prompt for ROUGE_PLAN_SLIM=1."""
    low = (clause_text or "").lower()
    if is_table_clause(clause_text):
        return (
            "Return only a complete Markdown table with one row per character/item listed in the context "
            "(first column = Character/Name; remaining columns = each requested attribute), filled concisely "
            "from the context. Do not leave cells blank or add commentary."
        )
    if clause_type == "code":
        if "regex" in low:
            return "Return only the regex pattern on one line. No backticks, no explanation, no extra text."
        if "sql" in low or "postgres" in low or "mysql" in low:
            return "Return only the SQL query in one fenced block. No comments or explanation."
        if "dockerfile" in low:
            return "Return only the Dockerfile in one fenced block. No commentary."
        if "yaml" in low or "yml" in low:
            return "Return only the YAML manifest in one fenced block. No commentary."
        if "bash" in low or "shell" in low:
            return "Return only the shell command in one fenced block. No comments or explanation."
        return "Return only concise code in one fenced block. No docstrings, no comments, no example usage, no explanation."
    if clause_type == "translate":
        return "Translate accurately into ALL requested target language(s), clearly labeled. Output only the translation(s) with no source-language words left untranslated."
    if clause_type == "creative":
        if "story" in low:
            if has_explicit_length(clause_text):
                return "Write a complete story with named human characters and a clear beginning, climax, and ending, following the requested length closely. No title or intro."
            return "Write a complete story (180-260 words) with named human characters and a clear beginning, climax, and ending. No title or intro."
        if "haiku" in low:
            return "Write only a 3-line haiku (5-7-5 syllables). No title or explanation."
        if "limerick" in low:
            return "Write only a 5-line limerick. No title or explanation."
        if "email" in low:
            return "Write only the short email body. No preamble or commentary."
        return "Produce only the requested creative piece. No title or commentary."
    if clause_type == "list":
        if re.search(r"\bcharacters?\b", low):
            return "List every named character mentioned in the context, one per line. Include all named people; do not list places or objects."
        return "Return only the requested items, one per line. No intro or outro."
    if re.search(r"\b(?:moral|quiz\s+question|subject\s+line)\b", low):
        return "Answer in exactly one concise line based strictly on the context. No intro or quotes commentary."
    if re.search(r"\bsummari[sz]e\b", low) and not has_explicit_length(clause_text):
        return "Summarize concisely in 2 short sentences. No preamble or extra commentary."
    return "Answer directly in the exact requested sentence count, separating sentences with periods. No preamble or extra commentary."


_WORD_NUMS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
}
_NUM_PAT = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty)"

_ELLIPSIS_LEAD_RE = re.compile(
    r"^(?:also\s+)?(another|one\s+that|one\s+more|a\s+second|also\s+one|the\s+other)\b",
    re.IGNORECASE,
)
_HEAD_VERB_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"((?:write|create|build|generate|compose|draft|list|give\s+me|find|show)\s+.+?)"
    r"(?:\s+(?:that|which|to|where|for|in|on|about|with)\b|[,;.]|$)",
    re.IGNORECASE,
)


def _parse_num(raw: str) -> Optional[int]:
    r = raw.strip().lower()
    if r.isdigit():
        return int(r)
    return _WORD_NUMS.get(r)


def expand_ellipsis(prev_text: str, cur_text: str) -> Optional[str]:
    """Expand an elliptical clause using the prior clause's task verb + object head."""
    if not prev_text or not cur_text:
        return None
    m_lead = _ELLIPSIS_LEAD_RE.match(cur_text.strip())
    if not m_lead:
        return None
    m_head = _HEAD_VERB_RE.match(prev_text.strip())
    if not m_head:
        return None
    head = m_head.group(1).strip(" ,;.")
    if len(head.split()) < 2:
        return None
    lead_word = m_lead.group(1).lower()
    rest = cur_text.strip()[m_lead.end():].strip()
    if lead_word in {"one that"}:
        rest = f"that {rest}".strip()
    if not rest:
        return None
    return f"{head} {rest}"


def detect_constraints(text: str) -> list[tuple[str, int]]:
    """Detect explicit count/length constraints in a clause instruction."""
    found: list[tuple[str, int]] = []
    # Sentences: "N-sentence", "in N sentences", "N sentences"
    m = re.search(rf"\b({_NUM_PAT})[\s-]+sentences?\b", text, re.IGNORECASE)
    if m:
        n = _parse_num(m.group(1))
        if n and n > 0:
            found.append(("sentences", n))
    # Lines: "one line", "one-line", "N-line", "N lines"
    m = re.search(rf"\b({_NUM_PAT})[\s-]+lines?\b", text, re.IGNORECASE)
    if m:
        n = _parse_num(m.group(1))
        if n and n > 0:
            found.append(("lines", n))
    # List items: "list N", "give me N", "N tips", "N items"
    m = re.search(
        rf"\b(?:list|give\s+me)\s+({_NUM_PAT})\b|\b({_NUM_PAT})\s+(?:tips?|items?)\b",
        text,
        re.IGNORECASE,
    )
    if m:
        n = _parse_num(m.group(1) or m.group(2))
        if n and n > 0:
            found.append(("list_items", n))
    # Words: "N words", "N-word" (distinguish ceiling vs target under ROUGE_EQUAL_CAPS=1)
    if _flag_on("ROUGE_EQUAL_CAPS"):
        m_w = re.search(r"\b(\d[\d,]*|\w+)[\s-]+words?\b", text, re.IGNORECASE)
        if m_w:
            raw_num = m_w.group(1).replace(",", "")
            n = int(raw_num) if raw_num.isdigit() else _parse_num(raw_num)
            if n and n > 0:
                num_esc = re.escape(m_w.group(1))
                is_ceiling = bool(
                    re.search(
                        r"\b(?:at\s+most|under|below|only|just|strictly|max(?:imum)?|limit(?:ed)?\s+to|"
                        r"no\s+more\s+than|not\s+(?:exceed(?:ing)?|more\s+than)|up\s+to|within|"
                        r"less\s+than|fewer\s+than)\s+(?:under\s+|below\s+|at\s+most\s+)?"
                        + num_esc
                        + r"[\s-]+words?\b"
                        r"|\b"
                        + num_esc
                        + r"[\s-]+words?\s+(?:only|max(?:imum)?|or\s+(?:less|fewer))\b",
                        text,
                        re.IGNORECASE,
                    )
                )
                found.append(("max_words" if is_ceiling else "target_words", n))
    else:
        m = re.search(rf"\b({_NUM_PAT})[\s-]+words?\b", text, re.IGNORECASE)
        if m:
            n = _parse_num(m.group(1))
            if n and n > 0:
                found.append(("max_words", n))
    return found


def constraint_hint(text: str, *, stronger: bool = False) -> str:
    """Plain-words constraint line appended to the leaf prompt."""
    hints: list[str] = []
    for kind, n in detect_constraints(text):
        if kind == "sentences":
            unit = "sentence" if n == 1 else "sentences"
            hints.append(
                f"IMPORTANT: Your answer must be EXACTLY {n} {unit} — no more, no fewer."
                if stronger
                else f"Use exactly {n} {unit}."
            )
        elif kind == "lines":
            unit = "line" if n == 1 else "lines"
            hints.append(
                f"IMPORTANT: Output EXACTLY {n} {unit} only."
                if stronger
                else f"Use exactly {n} {unit}."
            )
        elif kind == "list_items":
            unit = "item" if n == 1 else "items"
            if _flag_on("ROUGE_PLAN_SLIM") and not stronger:
                hints.append(f"List exactly {n} {unit}, one per line.")
            else:
                hints.append(
                    f"IMPORTANT: Provide EXACTLY {n} numbered {unit} — no more, no fewer."
                    if stronger
                    else f"Provide exactly {n} {unit}."
                )
        elif kind == "max_words":
            hints.append(
                f"IMPORTANT: Do NOT exceed {n} words. Finish cleanly before reaching {n} words."
                if stronger
                else f"Use strictly at most {n} words."
            )
        elif kind == "target_words":
            hints.append(
                f"IMPORTANT: Write approximately {n} words — develop the response fully and do not stop early."
                if stronger
                else f"Aim for approximately {n} words."
            )
    return " ".join(hints)


_META_TEXT_START_RE = re.compile(
    r"^\s*(?:the\s+task\s+is|i\s+will|as\s+an\s+ai|to\s+execute\b|"
    r"here\s+is\s+a\s+description\s+of\s+what\s+i\s+would)\b",
    re.IGNORECASE,
)
_CODE_INDICATOR_RE = re.compile(
    r"(?:\bdef\s+\w+\s*\(|\bclass\s+\w+|\bfunction\s+\w*\s*\(|"
    r"\b(?:const|let|var)\s+\w+\s*=|=>|"
    r"\b(?:SELECT|INSERT|UPDATE|DELETE|CREATE\s+TABLE)\b|"
    r"\bimport\s+\w+|#!|(?:\bdu|\bls|\bgrep|\bawk|\bsed)\s+-|\bfind\s+\S+|\b(?:git|docker)\s+\w+|\bcurl\s+\S+|"
    r"^\s*(?:FROM|RUN|EXPOSE|CMD|WORKDIR|COPY)\s+\S+|"
    r"^\s*(?:apiVersion|kind|metadata|spec)\s*:|"
    r"^\s*\^.*\$|\{[\s\S]{1,}\}|\breturn\s+\S+|print\s*\()",
    re.IGNORECASE | re.MULTILINE,
)


def looks_like_code(text: str) -> bool:
    """True when output contains plausible code/command/SQL/regex syntax."""
    if not text or not text.strip():
        return False
    stripped = text.strip()
    if _META_TEXT_START_RE.match(stripped):
        return False
    # Check inside fenced block if present
    inner = re.sub(r"^```\w*\s*\n?|\n?```$", "", stripped).strip()
    if not inner:
        return False
    # Single-line regex literal (e.g. ^[a-zA-Z0-9._%+-]+@...)
    if len(inner.splitlines()) == 1 and re.search(r"[\[\]()\\^+*?].*@", inner):
        return True
    return bool(_CODE_INDICATOR_RE.search(inner))


def is_meta_text(instruction: str, output: str) -> bool:
    """Detect meta-commentary or echoed instruction (>60% token overlap)."""
    out = (output or "").strip()
    if not out:
        return True
    if _META_TEXT_START_RE.match(out):
        return True
    out_toks = re.findall(r"[a-z0-9]+", out.lower())
    ins_toks = set(re.findall(r"[a-z0-9]+", (instruction or "").lower()))
    if len(out_toks) >= 4 and len(ins_toks) >= 4:
        overlap = sum(1 for t in out_toks if t in ins_toks) / len(out_toks)
        if overlap > 0.60 and not looks_like_code(out):
            return True
    return False


def trim_to_word_limit(text: str, max_words: int) -> str:
    """Trim prose cleanly at a sentence boundary so total word count <= max_words."""
    if max_words <= 0 or not text:
        return text
    words = text.split()
    if len(words) <= max_words:
        return text
    # Try cutting at the last sentence boundary that fits inside max_words
    head = " ".join(words[:max_words])
    m = list(re.finditer(r"[.!?]+(?:[\"'”’\)]*)(?=\s|$)", head))
    if m and m[-1].end() > len(head) // 3:
        return head[: m[-1].end()].strip()
    return head.rstrip(",;: ") + "."


def _strip_code_fences(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL).strip()


def _check_table_output(raw: str) -> tuple[bool, str]:
    """Verify Markdown table has header, separator, >=1 row, and no blank data cells."""
    table_lines = [ln.strip() for ln in raw.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
    if len(table_lines) < 3:
        return False, "table_missing_rows"
    sep = table_lines[1]
    if not re.search(r"---", sep):
        return False, "table_missing_separator"
    data_rows = table_lines[2:]
    header_cols = len([c for c in table_lines[0].strip("|").split("|")])
    for row in data_rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        if len(cells) < header_cols:
            return False, "table_short_row"
        if any(not c or c in {"-", "—", "N/A", "n/a", "Unknown", "unknown"} for c in cells):
            return False, "table_blank_cell"
    return True, "ok"


def check_leaf_output(clause_text: str, output: str, clause_type: str = "") -> tuple[bool, str]:
    """Deterministic post-leaf check (returns (ok, reason))."""
    raw = (output or "").strip()
    if not raw:
        return False, "empty_output"
    if is_meta_text(clause_text, raw):
        return False, "meta_text"
    if clause_type == "code" and not looks_like_code(raw):
        return False, "no_valid_code"
    if _flag_on("ROUGE_PLAN_SLIM") and is_table_clause(clause_text):
        ok_tbl, tbl_reason = _check_table_output(raw)
        if not ok_tbl:
            return False, tbl_reason

    non_code = _strip_code_fences(raw)
    for kind, n in detect_constraints(clause_text):
        if kind == "sentences":
            safe = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", non_code)
            safe = re.sub(r"(?m)^\s*\d+\.\s+", "", safe)
            sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", safe) if s.strip()]
            if len(sents) != n:
                return False, f"sentences={len(sents)}!=expected({n})"
        elif kind == "lines":
            non_empty = [ln for ln in non_code.splitlines() if ln.strip()]
            if len(non_empty) != n:
                return False, f"lines={len(non_empty)}!=expected({n})"
        elif kind == "list_items":
            bullets = [
                ln for ln in non_code.splitlines()
                if re.match(r"^\s*(?:\d+[.)]|[-*•])\s+\S+", ln)
            ]
            if bullets:
                count = len(bullets)
            elif _flag_on("ROUGE_PLAN_SLIM"):
                non_empty = [ln.strip() for ln in non_code.splitlines() if ln.strip()]
                if len(non_empty) == 1 and "," in non_empty[0]:
                    count = len([p for p in non_empty[0].split(",") if p.strip()])
                else:
                    count = len(non_empty)
            else:
                count = len(bullets)
            if count != n:
                return False, f"list_items={count}!=expected({n})"
        elif kind == "max_words":
            words = re.findall(r"\S+", non_code)
            if len(words) > n:
                return False, f"words={len(words)}>max({n})"
    return True, "ok"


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
    ellipsis_on = _flag_on("ROUGE_PLAN_ELLIPSIS")

    for idx, ctext in enumerate(clauses_text):
        dom, need_tie = _score_lexicon(ctext)
        signal = "lexicon"
        c_conf = 1.0
        expanded_text: Optional[str] = None
        expanded_from: Optional[str] = None

        # Completion NP ("another that checks...") inherits previous clause's domain
        if need_tie and idx > 0 and re.match(r"^(?:another|one)\s+that\b", ctext, re.IGNORECASE):
            prev_dom = domains[idx - 1]
            if prev_dom != "other":
                dom = prev_dom
                signal = "inherited"
                c_conf = 0.9
                need_tie = False

        if ellipsis_on and _ELLIPSIS_LEAD_RE.match(ctext):
            cand = expand_ellipsis(clauses_text[idx - 1], ctext) if idx > 0 else None
            if cand is not None:
                expanded_text = cand
                expanded_from = clauses_text[idx - 1]
            else:
                confidence = max(0.0, confidence - 0.3)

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
        cp: ClausePlan = ClausePlan(
            text=ctext,
            type=dom,
            difficulty=difficulty,
            route=route,
            max_tokens=max_tok,
            signal=signal,
        )
        if expanded_text is not None:
            cp["leaf_text"] = expanded_text
        if expanded_from is not None:
            cp["expanded_from"] = expanded_from
        clause_plans.append(cp)
        domains.append(dom)
        confidence *= c_conf

    # Apply connector ambiguity penalty (reduce by 0.2 per ambiguous connector)
    confidence = max(0.0, confidence - 0.2 * ambiguous_count)

    # Check explicit dependencies / overlapping / illustrative patterns
    deps, dep_reason = _find_deps(clauses_text, domains)
    deps_dag_on = _flag_on("ROUGE_PLAN_DAG_DEPS")
    if dep_reason is not None:
        if deps_dag_on and dep_reason == "dependent_clause" and deps:
            # Do NOT split in-place code/artifact refinements ("make the function recursive")
            if any(_DEPENDENT_REFINEMENT_RE.search(c) for c in clauses_text):
                return RulePlan(
                    decision="single",
                    clauses=clause_plans,
                    deps=deps,
                    confidence=round(confidence, 4),
                    reason="dependent_refinement",
                )
            # Keep every dependent clause cleanly linked to its real producer (e.g. story -> characters, story -> moral)
            if any(re.search(r"\bstory\b", c, re.IGNORECASE) for c in clauses_text):
                story_idx = next(i for i, c in enumerate(clauses_text) if re.search(r"\bstory\b", c, re.IGNORECASE))
                normalized_deps: list[list[int]] = []
                for later, earlier in deps:
                    if later > story_idx and re.search(r"\b(?:moral|characters?|cast)\b", clauses_text[later], re.IGNORECASE):
                        normalized_deps.append([later, story_idx])
                    else:
                        normalized_deps.append([later, earlier])
                # If a table clause follows a character-list clause, also depend on the list
                # so the table rows match the exact extracted character list.
                char_list_idx = next(
                    (
                        i for i, c in enumerate(clauses_text)
                        if i > story_idx
                        and domains[i] == "list"
                        and not is_table_clause(c)
                        and re.search(r"\b(?:characters?|cast)\b", c, re.IGNORECASE)
                    ),
                    None,
                )
                if char_list_idx is not None:
                    for i, c in enumerate(clauses_text):
                        if i > char_list_idx and is_table_clause(c):
                            if [i, story_idx] not in normalized_deps:
                                normalized_deps.append([i, story_idx])
                            if [i, char_list_idx] not in normalized_deps:
                                normalized_deps.append([i, char_list_idx])
                deps = normalized_deps
            # Check no clause is untyped when splitting a dependent DAG
            if all(d != "other" for d in domains):
                # Give story producers with table/attribute dependents extra room for concrete details
                if _flag_on("ROUGE_PLAN_SLIM"):
                    for i, cp in enumerate(clause_plans):
                        if cp["type"] == "creative" and "story" in cp["text"].lower():
                            if _has_table_dependent(clause_plans, deps, i):
                                cp["max_tokens"] = max(cp.get("max_tokens", 450), 512)
                # Refine short dependent instructions with explicit antecedent clarity
                seen_refined: set[int] = set()
                for later, earlier in deps:
                    if later in seen_refined:
                        continue
                    cp_l = clause_plans[later]
                    low_l = cp_l["text"].lower()
                    if "leaf_text" not in cp_l and is_table_clause(low_l):
                        base = cp_l["text"].strip()
                        lead = base if _INLINE_VERB_START_RE.match(base) else f"Create {base}"
                        cp_l["leaf_text"] = f"{lead} using only the details from the context above."
                        seen_refined.add(later)
                    elif "leaf_text" not in cp_l and re.search(r"\b(?:moral|characters?|cast|suspects?|villains?|clues?)\b", low_l):
                        cp_l["leaf_text"] = f"{cp_l['text'].strip()} (from the story above)"
                        seen_refined.add(later)
                    elif "leaf_text" not in cp_l and re.search(r"\bsubject\s+line\b", low_l):
                        cp_l["leaf_text"] = "Write one concise email subject line for the email above."
                        seen_refined.add(later)
                    elif "leaf_text" not in cp_l and re.search(r"\bquiz\s+question\b", low_l):
                        cp_l["leaf_text"] = "Write one concise quiz question based on the summary above."
                        seen_refined.add(later)
                    elif "leaf_text" not in cp_l and re.search(r"\b(?:headline|tagline|slogan)\b", low_l):
                        cp_l["leaf_text"] = f"{cp_l['text'].strip()} (based on the text above)"
                        seen_refined.add(later)
                return RulePlan(
                    decision="split",
                    clauses=clause_plans,
                    deps=deps,
                    confidence=round(max(confidence, 0.7), 4),
                    reason="dependent_dag",
                )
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
    r"(?:write|create|list\s+out|list|give\s+me|give|explain|summari[sz]e|describe|"
    r"calculate|compute|convert|translate|find|count|generate|compose|draft|"
    r"outline|plan|make|add|tell\s+me|show\s+me|build)\s+",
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


_DANGLING_LABEL_WORDS = frozenset(
    {"such", "as", "about", "of", "the", "a", "an", "for", "with", "in", "and", "to", "by", "on"}
)


def _short_clause_label(clause_text: str, max_words: int = 8) -> str:
    short = _LEADING_TASK_VERB_RE.sub("", clause_text.strip()).strip(" .,:;")
    if _flag_on("ROUGE_PLAN_SLIM"):
        short = re.sub(r"^(?:a|an)\s+table\s+(?:about|of|for|with|showing|mapping)\s+", "", short, flags=re.IGNORECASE)
        short = re.sub(r"\s+such\s+as\b.*$", "", short, flags=re.IGNORECASE)
    if not short:
        short = clause_text.strip(" .,:;")
    words = short.split()[:max_words]
    if _flag_on("ROUGE_PLAN_SLIM"):
        while len(words) > 1 and words[-1].lower().strip(".,:;") in _DANGLING_LABEL_WORDS:
            words.pop()
    return " ".join(words)


def _detect_code_lang(clause_text: str) -> str:
    low = clause_text.lower()
    if "dockerfile" in low:
        return "dockerfile"
    if "yaml" in low or "yml" in low:
        return "yaml"
    if "python" in low or "pytest" in low or "pydantic" in low:
        return "python"
    if "javascript" in low or "js " in low:
        return "javascript"
    if "sql" in low or "postgres" in low or "mysql" in low or "sqlite" in low:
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

    # Ensure code leaves are fenced ONLY when content looks like real code
    if clause.get("type") == "code":
        checks_on = _flag_on("ROUGE_PLAN_CHECKS")
        if checks_on:
            if not looks_like_code(cleaned):
                marker = "(no valid code produced)"
                if marker not in cleaned:
                    cleaned = f"{marker}\n\n{cleaned}"
            elif "```" not in cleaned:
                if cleaned.startswith("`") and cleaned.endswith("`") and "\n" not in cleaned:
                    cleaned = cleaned.strip("`").strip()
                lang = _detect_code_lang(clause.get("leaf_text") or clause["text"])
                cleaned = f"```{lang}\n{cleaned}\n```"
        elif "```" not in cleaned:
            lang = _detect_code_lang(clause["text"])
            cleaned = f"```{lang}\n{cleaned}\n```"

    # Under ROUGE_PLAN_SLIM=1, ensure plain multi-line non-table list outputs render
    # as Markdown bullets so Streamlit doesn't collapse them onto one line.
    if (
        _flag_on("ROUGE_PLAN_SLIM")
        and clause.get("type") == "list"
        and not is_table_clause(clause.get("text", ""))
        and not cleaned.startswith("|")
    ):
        non_empty = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        if len(non_empty) >= 2 and all(
            not re.match(r"^(?:[-*•]|\d+[.)]|#)", ln) and len(ln.split()) <= 16
            for ln in non_empty
        ):
            cleaned = "\n".join(f"- {ln}" for ln in non_empty)

    return cleaned


def render_join(plan: RulePlan, leaf_outputs: list[str]) -> str:
    """Deterministically join leaf outputs using Template B (idempotent, no LLM)."""
    clauses = plan["clauses"]
    n = len(clauses)
    slim = _flag_on("ROUGE_PLAN_SLIM")
    sections = [] if slim else [f"Here are the answers to your {n} requests."]
    for idx, clause in enumerate(clauses, start=1):
        raw = leaf_outputs[idx - 1] if idx - 1 < len(leaf_outputs) else ""
        label = (
            "Table"
            if slim and is_table_clause(clause["text"])
            else _TYPE_LABELS.get(clause["type"], "Other")
        )
        short = _short_clause_label(clause["text"])
        heading = f"### {idx}. {label}: {short}"
        body = _cleanup_leaf(clause, raw, heading)
        sections.append(f"{heading}\n\n{body}")
    return "\n\n---\n\n".join(sections)

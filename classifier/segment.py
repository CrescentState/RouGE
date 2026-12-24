"""Clause segmentation: sentence split + conjunction heuristics (Phase 2).

Deliberately not a dependency parser. Handles:
  - multi-sentence prompts (implicit split on sentence boundaries)
  - coordinating connectors: "and then", "also", "additionally", ";"
Protects against false splits where 'and' appears inside quotes/strings.

Pasted source material (a LOG block, a fenced code sample, or a run of log
lines) is split off before clause typing. It is payload/context, not an
instruction, so it must never become a routable clause.
"""
from __future__ import annotations
import os
import re


def _fix_segmentation_enabled() -> bool:
    raw = os.getenv("ROUGE_FIX_SEGMENTATION")
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}

_CONNECTORS = re.compile(
    r"(?:,\s*|\s+)(?:and then|and also|also|additionally|then|besides|"
    r"next|after that|furthermore|moreover)(?:\s+)", re.IGNORECASE)

# Plain "and" is only a task boundary when it introduces another explicit
# imperative. This handles "write a story and extract its lessons" without
# breaking noun phrases such as "research and development". The verb list
# covers task phrasings seen in real prompts ("point out the key points",
# "rank the candidates", ...) that otherwise never split into clauses.
_TASK_VERBS = (
    "analyze|build|choose|compare|compose|continue|create|describe|"
    "draft|explain|extract|find|fix|generate|give|identify|implement|list|outline|"
    "pick|plan|point|prepare|provide|rank|recommend|return|rewrite|select|show|"
    "suggest|summarize|tell|translate|write"
)
_TASK_VERB_SET = frozenset(_TASK_VERBS.split("|"))
_PLAIN_AND_TASK = re.compile(
    rf"\s+and\s+(?=(?:{_TASK_VERBS})\b)",
    re.IGNORECASE,
)
_CONNECTORS_FIXED = re.compile(
    rf"(?:,\s*|\s+)(?:and then|and also|also|additionally|then|besides|"
    rf"after that|furthermore|moreover|next(?=[,\s]+(?:{_TASK_VERBS})\b))(?:\s+)",
    re.IGNORECASE,
)
_NOUN_MODIFIER_PREFIX = re.compile(
    r"\b(?:the|a|an|this|that|our|their|your|its)\s+[a-z]+\s*$",
    re.IGNORECASE,
)
_VERB_OBJECT_FOLLOWERS = re.compile(
    r"^(?:the|a|an|this|that|these|those|my|your|its|his|her|our|their|"
    r"all|every|each|some|any|no|out|up|down|in|on|off|to|for|from|with|about|them|it)\b",
    re.IGNORECASE,
)

# A comma followed by an imperative verb is a task boundary when the text
# before it is already an imperative task. This catches prompts that list
# deliverables without a connector:
#   "Extract the emails, write a script that validates them, and summarize..."
# Noun lists ("sort, filter and map the records") and subordinate clauses
# ("a tool that parses, validates and stores data") do not start with a task
# verb, so they stay intact.
_COMMA_TASK = re.compile(
    rf",\s+(?=(?:{_TASK_VERBS})\b)",
    re.IGNORECASE,
)
_FIRST_TOKEN = re.compile(r"^\s*(?:please\s+)?([a-z]+)", re.IGNORECASE)
# Discourse ordinals do not change the imperative: "First, summarize ..." is
# still a summarization clause. They are stripped only for the verb check so
# the clause text itself stays verbatim.
_LEADING_ORDINAL = re.compile(
    r"^\s*(?:first|second|third|fourth|fifth|finally|lastly|to begin)\b[\s,;:]*(?:and\s+)?",
    re.IGNORECASE,
)

# A labelled block ("LOG:", "OUTPUT:", ...) is payload from the label onward.
_PAYLOAD_LABEL = re.compile(
    r"(?im)^[ \t]*(?:logs?|log[ \t]+output|output|input|data|transcript|"
    r"content|payload|source)[ \t]*:[ \t]*"
)
# Inline markers keep the instruction phrase and attach everything after the
# colon as payload ("Summarize the text below: <data>").
_INLINE_PAYLOAD_MARKER = re.compile(
    r"(?i)\b(?:below|following|as\s+follows)\s*:"
)
_FENCED_CODE = re.compile(r"```")
# A run of timestamped lines is source material even without a label. Lines
# such as "2026-10-28 08:00:01 INFO ..." or "[08:00:01] ERROR ..." match.
_LOG_LINE = re.compile(
    r"^\s*(?:\[?\d{4}[-/]\d{2}[-/]\d{2}[ T]\d{2}:\d{2}:\d{2}"
    r"(?:[.,]\d+)?\]?|\[?\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\]?)\b"
)
_LOG_LINE_FIXED = re.compile(
    r"^\s*(?:\[?\d{4}[-/]\d{2}[-/]\d{2}[ T]\d{2}:\d{2}:\d{2}"
    r"(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\]?|\[?\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\]?)(?=\s|$)"
)
PAYLOAD_MIN_LOG_LINES = 3


def _log_run_span(prompt: str) -> tuple[int, int] | None:
    """Return ``(start, end)`` byte offsets of the first contiguous log run."""
    lines = prompt.splitlines(keepends=True)
    offsets: list[int] = []
    offset = 0
    for line in lines:
        offsets.append(offset)
        offset += len(line)
    run_start_idx: int | None = None
    run_length = 0
    log_re = _LOG_LINE_FIXED if _fix_segmentation_enabled() else _LOG_LINE
    for index, line in enumerate(lines):
        if log_re.match(line):
            if run_length == 0:
                run_start_idx = index
            run_length += 1
            if run_length >= PAYLOAD_MIN_LOG_LINES:
                end_idx = index
                probe = index + 1
                while probe < len(lines):
                    if log_re.match(lines[probe]):
                        end_idx = probe
                        probe += 1
                    elif not lines[probe].strip():
                        # Keep blank lines only if another log line follows.
                        lookahead = probe + 1
                        while lookahead < len(lines) and not lines[lookahead].strip():
                            lookahead += 1
                        if lookahead < len(lines) and log_re.match(lines[lookahead]):
                            end_idx = lookahead
                            probe = lookahead + 1
                        else:
                            break
                    else:
                        break
                assert run_start_idx is not None
                return offsets[run_start_idx], offsets[end_idx] + len(lines[end_idx])
        else:
            run_start_idx = None
            run_length = 0
    return None


def _log_run_start(prompt: str) -> int | None:
    """Offset of the first run of PAYLOAD_MIN_LOG_LINES timestamped lines."""
    span = _log_run_span(prompt)
    return span[0] if span is not None else None


def split_payload(prompt: str) -> tuple[str, str]:
    """Return ``(instructions, payload)`` for one prompt.

    Payload starts at the earliest of: a labelled block, a fenced code block,
    an inline "below:/following:" marker, or a run of timestamped log lines.
    With ROUGE_FIX_SEGMENTATION=1, an unlabeled timestamped log run captures only
    the contiguous log block so trailing instructions remain instruction text.
    """
    starts: list[int] = []
    label = _PAYLOAD_LABEL.search(prompt)
    if label:
        starts.append(label.start())
    fence = _FENCED_CODE.search(prompt)
    if fence:
        starts.append(fence.start())
    inline = _INLINE_PAYLOAD_MARKER.search(prompt)
    if inline and prompt[inline.end():].strip():
        starts.append(inline.end())
    log_span = _log_run_span(prompt)
    if log_span is not None:
        starts.append(log_span[0])
    if not starts:
        return prompt, ""
    start = min(starts)
    if _fix_segmentation_enabled() and log_span is not None and start == log_span[0]:
        before = prompt[: log_span[0]].rstrip()
        payload = prompt[log_span[0] : log_span[1]].strip()
        after = prompt[log_span[1] :].strip()
        instructions = "\n".join(part for part in (before, after) if part)
        return instructions, payload
    instructions = prompt[:start].rstrip()
    payload = prompt[start:].strip()
    return instructions, payload


def starts_with_task_verb(text: str) -> bool:
    """True when the clause opens with an imperative from the task vocabulary."""
    candidate = _LEADING_ORDINAL.sub("", text.strip())
    token = _FIRST_TOKEN.match(candidate)
    if not token:
        return False
    verb = token.group(1).lower()
    if verb in _TASK_VERB_SET:
        return True
    return _fix_segmentation_enabled() and verb == "count"


def _split_comma_tasks(text: str) -> list[str]:
    """Split ', write ...' only when the preceding part starts as a task."""
    parts: list[str] = []
    start = 0
    for match in _COMMA_TASK.finditer(text):
        head = text[start : match.start()]
        token = _FIRST_TOKEN.match(head)
        if token and token.group(1).lower() in _TASK_VERB_SET:
            parts.append(head)
            start = match.end()
    if not parts:
        return [text]
    parts.append(text[start:])
    return parts

_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+")

# An 'and' inside quotes or code fences must not trigger a split.
_PROTECTED = re.compile(r'["\'].*?["\']|`[^`]*`|```.*?```', re.DOTALL)

# After sentence-splitting, a clause can keep a leading connector
# ("moreover, write a SQL query...") that dilutes prototype matching.
# Strip it: the remainder carries the task verb.
_LEADING_CONNECTOR = re.compile(
    r"^(?:and then|and also|also|additionally|then|besides|"
    r"next|after that|furthermore|moreover)\b[\s,;]*",
    re.IGNORECASE,
)


def _strip_leading_connector(piece: str) -> str:
    previous = None
    current = piece.strip()
    while current != previous:
        previous = current
        current = _LEADING_CONNECTOR.sub("", current).strip()
    return current

def _split_plain_and_fixed(text: str) -> list[str]:
    """Split on 'and <task_verb>' unless it is a compound noun modifier."""
    parts: list[str] = []
    start = 0
    for match in _PLAIN_AND_TASK.finditer(text):
        head = text[start : match.start()]
        tail = text[match.end() :].strip()
        after_verb = tail.split(None, 1)[1] if len(tail.split(None, 1)) > 1 else ""
        if _NOUN_MODIFIER_PREFIX.search(head) and after_verb and not _VERB_OBJECT_FOLLOWERS.match(after_verb):
            continue
        parts.append(head)
        start = match.end()
    if not parts:
        return [text]
    parts.append(text[start:])
    return parts


def _merge_fragments(clauses: list[str]) -> list[str]:
    """Merge only fragments that do not start with a task verb into a neighbour."""
    if len(clauses) <= 1:
        return clauses
    merged: list[str] = []
    pending = ""
    for clause in clauses:
        if pending:
            clause = f"{pending} {clause}".strip()
            pending = ""
        is_frag = not starts_with_task_verb(clause)
        if is_frag:
            if merged:
                merged[-1] = f"{merged[-1]} {clause}".strip()
            else:
                pending = clause
        else:
            merged.append(clause)
    if pending:
        if merged:
            merged[-1] = f"{merged[-1]} {pending}".strip()
        else:
            merged.append(pending)
    return merged


def _segment_instructions(prompt: str) -> list[str]:
    if not prompt.strip():
        return []
    fix = _fix_segmentation_enabled()
    # mask protected regions so connectors inside them are invisible
    # rebuild the string by inserting tokens at match spans (avoids
    # masked.replace() corrupting duplicate quoted strings).
    masked_parts: list[str] = []
    keep: dict[str, str] = {}
    prev_end = 0
    for i, m in enumerate(_PROTECTED.finditer(prompt)):
        tok = f"\x00{i}\x00"
        keep[tok] = m.group(0)
        masked_parts.append(prompt[prev_end:m.start()])
        masked_parts.append(tok)
        prev_end = m.end()
    masked_parts.append(prompt[prev_end:])
    masked = "".join(masked_parts)

    raw_sents = _SENT_SPLIT.split(masked)
    if fix and len(raw_sents) > 1:
        grouped_sents: list[str] = []
        pending_ctx = ""
        for sent in raw_sents:
            stripped_sent = _strip_leading_connector(sent.strip())
            if starts_with_task_verb(stripped_sent):
                if pending_ctx:
                    grouped_sents.append(f"{pending_ctx} {sent.strip()}".strip())
                    pending_ctx = ""
                else:
                    grouped_sents.append(sent)
            elif grouped_sents:
                grouped_sents[-1] = f"{grouped_sents[-1]} {sent.strip()}".strip()
            else:
                pending_ctx = f"{pending_ctx} {sent.strip()}".strip() if pending_ctx else sent.strip()
        if pending_ctx:
            if grouped_sents:
                grouped_sents[-1] = f"{grouped_sents[-1]} {pending_ctx}".strip()
            else:
                grouped_sents.append(pending_ctx)
        raw_sents = grouped_sents

    conn_re = _CONNECTORS_FIXED if fix else _CONNECTORS
    pieces: list[str] = []
    for sent in raw_sents:
        parts = []
        for explicit_part in conn_re.split(sent):
            for comma_part in _split_comma_tasks(explicit_part):
                if fix:
                    parts.extend(_split_plain_and_fixed(comma_part))
                else:
                    parts.extend(_PLAIN_AND_TASK.split(comma_part))
        cleaned = []
        for part in parts:
            stripped = _strip_leading_connector(part.strip())
            # A split before "and <verb>" leaves the preceding comma attached:
            # "write a script that validates them," reads as an unfinished
            # fragment to the generator, so drop the separator.
            stripped = stripped.rstrip(" \t,")
            if stripped:
                cleaned.append(stripped)
        pieces.extend(cleaned if cleaned else [sent.strip()])

    out = []
    for p in pieces:
        for tok, orig in keep.items():
            p = p.replace(tok, orig, 1)  # replace at most once per token
        out.append(p)
    if fix:
        out = _merge_fragments(out)
    return out


def segment_with_payload(prompt: str) -> tuple[list[str], str]:
    """Segment instruction clauses and return attached payload separately."""
    instructions, payload = split_payload(prompt)
    return _segment_instructions(instructions), payload


def segment(prompt: str) -> list[str]:
    """Segment only the instruction clauses; payload is not a clause."""
    return segment_with_payload(prompt)[0]

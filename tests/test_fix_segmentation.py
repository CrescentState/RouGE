"""Tests for ROUGE_FIX_SEGMENTATION (default OFF, fixes SEG-1, SEG-2, SEG-3)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from classifier.segment import segment, segment_with_payload, split_payload
from gen_test_prompts import log_lines, mixed_prompt
from tests.golden.runner import build_prompt_suite

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fix_segmentation_unset(monkeypatch) -> None:
    monkeypatch.delenv("ROUGE_FIX_SEGMENTATION", raising=False)


@pytest.mark.usefixtures("fix_segmentation_unset")
def test_fix_segmentation_off_by_default() -> None:
    prompt = f"Summarize this server log.\n{log_lines(110)}"
    clauses, payload = segment_with_payload(prompt)
    assert len(clauses) == 2
    assert payload == ""


def test_seg1_unlabeled_iso_z_log_masked_when_on(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_SEGMENTATION", "1")
    prompt = f"Summarize this server log.\n{log_lines(110)}"
    clauses, payload = segment_with_payload(prompt)
    assert clauses == ["Summarize this server log."]
    assert len(payload.splitlines()) == 110


def test_seg2_ten_sentence_single_intent_when_on(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_SEGMENTATION", "1")
    prompt = (
        "Summarize the quarterly engineering report for executive leadership. "
        "Focus on the major reliability milestones achieved during Q3. "
        "Highlight any incidents that caused customer-facing downtime. "
        "Include the root causes identified during postmortems. "
        "Keep the tone neutral and factual throughout. "
        "Avoid mentioning internal team names or individual contributors. "
        "Limit the entire summary to three short paragraphs. "
        "Use plain language suitable for non-technical stakeholders. "
        "Emphasize concrete metrics such as latency and uptime percentages. "
        "Do not include speculative future roadmap items."
    )
    clauses = segment(prompt)
    assert len(clauses) == 1


def test_seg3_noun_phrases_not_split_when_on(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_SEGMENTATION", "1")
    assert segment("Explain the research and development budget for next year.") == [
        "Explain the research and development budget for next year."
    ]
    assert segment("Explain the design and build process for the new bridge.") == [
        "Explain the design and build process for the new bridge."
    ]


def test_short_real_tasks_are_not_merged_when_on(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_SEGMENTATION", "1")
    assert segment("Summarize the log. Write a poem.") == [
        "Summarize the log.",
        "Write a poem.",
    ]
    assert segment("List the errors. Fix the bug.") == [
        "List the errors.",
        "Fix the bug.",
    ]
    assert segment("Extract the dates. Count them.") == [
        "Extract the dates.",
        "Count them.",
    ]


def test_split_payload_preserves_trailing_instructions_and_variants(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_SEGMENTATION", "1")

    # mixed_prompt(40) and mixed_prompt(110): all 3 trailing instructions survive as clauses
    for n in (40, 110):
        pr = mixed_prompt(n)
        clauses, payload = segment_with_payload(pr)
        joined = " ".join(clauses)
        assert len(payload.splitlines()) == n
        assert "Count the HTTP status codes" in joined
        assert "list the most frequent error message" in joined
        assert "summarize the incident" in joined
        assert "Count the HTTP status codes" not in payload
        assert len(clauses) == 3

    # Instructions after the log only (and with blank line)
    after_only = f"{log_lines(10)}\n\nSummarize the incident and list the error codes."
    c_after, p_after = segment_with_payload(after_only)
    assert len(p_after.splitlines()) == 10
    assert len(c_after) == 2

    # Instructions both before and after the log with blank line
    both = f"Analyze this log.\n{log_lines(10)}\n\nSummarize the incident."
    c_both, p_both = segment_with_payload(both)
    assert len(p_both.splitlines()) == 10
    assert c_both == ["Analyze this log.", "Summarize the incident."]

    # Log-only (single instruction before log), fenced-log, and LOG:-marker prompts
    for variant in (
        f"Summarize this server log.\n{log_lines(40)}",
        f"Summarize this server log.\n```\n{log_lines(40)}\n```",
        f"Summarize this server log.\nLOG:\n{log_lines(40)}",
    ):
        cls, pay = segment_with_payload(variant)
        assert cls == ["Summarize this server log."]
        assert pay

    # 300-line payload works without dropping trailing instructions
    cls_300, pay_300 = segment_with_payload(mixed_prompt(300))
    assert len(pay_300.splitlines()) == 300
    assert "summarize the incident" in " ".join(cls_300)


def _independent_instruction_text(prompt: str) -> str:
    """Extract non-payload instruction text independently of split_payload."""
    # (b) Remove contents of triple-backtick fences.
    text = re.sub(r"```.*?```", "", prompt, flags=re.DOTALL)
    # (c) Remove the block after a LOG: marker.
    text = re.sub(r"(?ims)^[ \t]*LOG:[ \t]*.*$", "", text)
    # (a) Remove lines matching a simple timestamp regex.
    ts_line = re.compile(r"^\s*\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}")
    kept = [line for line in text.splitlines() if not ts_line.match(line)]
    return "\n".join(kept)


def test_golden_invariant_no_non_payload_instruction_text_lost(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_SEGMENTATION", "1")
    connectors = {
        "and",
        "also",
        "then",
        "additionally",
        "besides",
        "next",
        "after",
        "that",
        "furthermore",
        "moreover",
    }
    frozen, etc = build_prompt_suite()
    all_prompts = {**frozen, **etc}
    for pid, prompt in all_prompts.items():
        instructions = _independent_instruction_text(prompt)
        clauses, _ = segment_with_payload(prompt)
        clause_text = " ".join(clauses)
        for sent in re.split(r"(?<=[.!?;])\s+", instructions.strip()):
            # Check content words of every non-payload sentence survive in clauses
            words = [
                w
                for w in re.findall(r"[A-Za-z0-9_]{3,}", sent)
                if w.lower() not in connectors
            ]
            missing = [w for w in words if w not in clause_text]
            assert not missing, f"{pid} lost instruction words {missing} from {sent!r}"


def test_mixed_prompt_three_instructions_in_clauses(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_SEGMENTATION", "1")
    expected_instructions = (
        "Count the HTTP status codes",
        "list the most frequent error message",
        "summarize the incident",
    )
    for n in (40, 110):
        clauses, _ = segment_with_payload(mixed_prompt(n))
        for instr in expected_instructions:
            assert any(instr in clause for clause in clauses), (
                f"mixed_prompt({n}) missing {instr!r} from clauses={clauses!r}"
            )


def test_70_bank_and_benchmark_prompts_do_not_regress(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_SEGMENTATION", "1")
    bank = json.loads(
        (ROOT / "classifier" / "bank" / "prototype_bank.json").read_text(encoding="utf-8")
    )
    bank_prompts = []
    for cat, count in (
        ("summarization", 13),
        ("extraction", 13),
        ("code_generation", 12),
        ("creative_writing", 12),
    ):
        bank_prompts.extend(bank[cat][:count])
    for pr in bank_prompts:
        assert len(segment(pr)) == 1, f"Bank regression: {pr}"

    eval_rows = [
        json.loads(line)
        for line in (ROOT / "classifier" / "data" / "evaluation.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    by_group: dict[str, list[dict]] = {}
    for r in eval_rows:
        by_group.setdefault(r["group"], []).append(r)
    selected = []
    for grp, take in (
        ("summarization", 3),
        ("extraction", 3),
        ("code_generation", 3),
        ("creative_writing", 3),
        ("mixed_intent", 4),
        ("unknown", 2),
        ("segmentation", 2),
    ):
        selected.extend(by_group[grp][:take])
    for item in selected:
        exp = len(item["expected_task_types"])
        got = len(segment(item["prompt"]))
        assert got == exp, f"Eval regression {item['id']}: exp={exp} got={got}"

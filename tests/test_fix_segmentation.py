"""Tests for ROUGE_FIX_SEGMENTATION (default OFF, fixes SEG-1, SEG-2, SEG-3)."""
from __future__ import annotations

import json
from pathlib import Path

from classifier.segment import segment, segment_with_payload
from gen_test_prompts import log_lines

ROOT = Path(__file__).resolve().parents[1]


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

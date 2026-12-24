"""Unit tests for ROUGE_FIX_DIRECT_PROMPT (default OFF)."""
from __future__ import annotations

import importlib

import pipeline
from classifier import ClassificationResult, Clause
from DAG.decompose import GenerationResult

decompose_mod = importlib.import_module("DAG.decompose")


_REMOVED = (
    " Begin directly and do not discuss routing, DAGs, fallback, or internal processing."
)


def test_fallback_system_prompt_flag_off_exact(monkeypatch) -> None:
    monkeypatch.delenv("ROUGE_FIX_DIRECT_PROMPT", raising=False)
    assert decompose_mod.get_fallback_system_prompt() == decompose_mod.FALLBACK_SYSTEM_PROMPT
    assert _REMOVED.strip() in decompose_mod.get_fallback_system_prompt()

    monkeypatch.setenv("ROUGE_FIX_DIRECT_PROMPT", "0")
    assert decompose_mod.get_fallback_system_prompt() == decompose_mod.FALLBACK_SYSTEM_PROMPT


def test_fallback_system_prompt_flag_on_removes_only_target_sentence(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_DIRECT_PROMPT", "1")
    clean = decompose_mod.get_fallback_system_prompt()
    assert clean == decompose_mod.FALLBACK_SYSTEM_PROMPT.replace(_REMOVED, "")
    assert "Begin directly" not in clean
    assert "routing, DAGs, fallback" not in clean
    # Every other sentence stays intact
    assert "Answer every explicit part of the original user request in one coherent, self-contained response." in clean
    assert "Follow any requested format, ordering, headings, item counts, or schema exactly." in clean
    assert "Produce requested artifacts such as stories, code, letters, or plans in full, then include any requested analysis or extracted points." in clean


def test_direct_answer_uses_flag(monkeypatch) -> None:
    seen: list[str] = []

    def fake_gen(prompt: str, **kwargs):
        seen.append(kwargs["system_prompt"])
        return GenerationResult(
            response="ok",
            input_tokens=10,
            generated_tokens=2,
            max_tokens_used=512,
            context_size=8192,
        )

    monkeypatch.setattr(pipeline, "generate_int8", fake_gen)
    cls = ClassificationResult(
        prompt_id="p1",
        clauses=[
            Clause(
                id=1,
                text="Write a story",
                task_type="creative_writing",
                confidence=0.6,
                margin=0.2,
                token_count=3,
                base_entropy="high",
            )
        ],
        aggregate_label="complex",
        segmentation_method="sentence_split_conjunction",
    )

    monkeypatch.delenv("ROUGE_FIX_DIRECT_PROMPT", raising=False)
    pipeline._direct_answer(
        run_id="r_off",
        clean_prompt="Write a story",
        classification=cls,
        token_length=3,
        engine="INT8",
        purpose="breakeven_direct",
        resolved_via="breakeven_direct",
        note="n",
        classify_note="c",
    )
    monkeypatch.setenv("ROUGE_FIX_DIRECT_PROMPT", "1")
    pipeline._direct_answer(
        run_id="r_on",
        clean_prompt="Write a story",
        classification=cls,
        token_length=3,
        engine="INT8",
        purpose="breakeven_direct",
        resolved_via="breakeven_direct",
        note="n",
        classify_note="c",
    )
    assert seen[0] == decompose_mod.FALLBACK_SYSTEM_PROMPT
    assert seen[1] == decompose_mod.FALLBACK_SYSTEM_PROMPT.replace(_REMOVED, "")

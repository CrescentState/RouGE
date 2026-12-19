"""Tests for F4 (fix/vram-gate-cost, ROUGE_FIX_VRAM_COST default OFF)."""
from __future__ import annotations

import importlib

from DAG.dag_models import DagNode
from DAG.decompose import GenerationResult

decomp_mod = importlib.import_module("DAG.decompose")


def test_vram_gate_flag_off_blocks_at_750mb(monkeypatch) -> None:
    monkeypatch.delenv("ROUGE_FIX_VRAM_COST", raising=False)
    monkeypatch.setattr(decomp_mod, "get_free_vram_mb", lambda: 750.0)
    node = DagNode(
        node_id="root",
        text="Summarize the log and write a Python script.",
        intent_type="mixed_intent",
        token_length=12,
    )
    res = decomp_mod.decompose(node, 0, original_full_prompt=node.text)
    assert res.resolved_via == "leaf"


def test_vram_gate_flag_on_allows_750mb_when_preallocated(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_VRAM_COST", "1")
    monkeypatch.setenv("ROUGE_PARALLEL_SLOTS", "1")
    monkeypatch.delenv("ROUGE_DYNAMIC_LOAD", raising=False)
    monkeypatch.setattr(decomp_mod, "get_free_vram_mb", lambda: 750.0)
    node = DagNode(
        node_id="root",
        text="Summarize the log and write a Python script.",
        intent_type="mixed_intent",
        token_length=12,
    )
    res = decomp_mod.decompose(
        node,
        0,
        original_full_prompt=node.text,
        clause_task_types=["summarization", "code_generation"],
        clause_entropies=["low", "high"],
        clause_texts=["Summarize the log", "write a Python script"],
    )
    assert decomp_mod.effective_vram_cost_per_decompose_mb() == 0.0
    assert res.resolved_via == "decomposed"
    assert len(res.children) == 2


def test_vram_gate_flag_on_blocks_in_dynamic_mode(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_VRAM_COST", "1")
    monkeypatch.setenv("ROUGE_PARALLEL_SLOTS", "2")
    monkeypatch.setattr(decomp_mod, "get_free_vram_mb", lambda: 750.0)
    node = DagNode(
        node_id="root",
        text="Summarize the log and write a Python script.",
        intent_type="mixed_intent",
        token_length=12,
    )
    res = decomp_mod.decompose(node, 0, original_full_prompt=node.text)
    assert decomp_mod.effective_vram_cost_per_decompose_mb() == 350.0
    assert res.resolved_via == "leaf"


def test_six_clause_prompt_makes_zero_planner_calls_when_on(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_VRAM_COST", "1")
    monkeypatch.delenv("ROUGE_PARALLEL_SLOTS", raising=False)
    monkeypatch.setattr(decomp_mod, "get_free_vram_mb", lambda: 6000.0)

    planner_calls = 0

    def _fail_if_called(*args, **kwargs):
        nonlocal planner_calls
        planner_calls += 1
        raise AssertionError("Planner must not be called for >4 clauses")

    monkeypatch.setattr(decomp_mod, "call_int4_engine", _fail_if_called)
    monkeypatch.setattr(
        decomp_mod,
        "generate_int8",
        lambda *a, **kw: GenerationResult(
            response="Fallback response.",
            input_tokens=40,
            generated_tokens=5,
            max_tokens_used=256,
        ),
    )

    clauses = [
        "Summarize the report",
        "extract the dates",
        "write a Python script",
        "compose a poem",
        "list the risks",
        "draft an email",
    ]
    node = DagNode(
        node_id="root",
        text=". ".join(clauses),
        intent_type="mixed_intent",
        token_length=40,
    )
    res = decomp_mod.decompose(
        node,
        0,
        original_full_prompt=node.text,
        clause_texts=clauses,
    )
    assert planner_calls == 0
    assert res.resolved_via == "int8_fallback"

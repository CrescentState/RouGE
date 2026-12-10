"""Regression tests for the four MemGate correctness fixes."""

from __future__ import annotations

import importlib
import logging

import pytest

import pipeline
from classifier import classify
from classifier import aggregate as aggregate_module
from classifier.contracts import ClassificationResult
from classifier.entropy import LENGTH_ESCALATION_TOKENS
from classifier.segment import segment, segment_with_payload
from DAG.dag_models import DagNode
from DAG.decompose import GenerationResult, TokenCountResult, decompose

decompose_module = importlib.import_module("DAG.decompose")


TEST_INSTRUCTIONS = (
    "First, summarize the server log below in a short paragraph covering the "
    "main failures and their frequency. Then write a Python script that parses "
    "this log format and flags the error types you found in the summary."
)


def _log_prompt(line_count: int = 100) -> str:
    lines = [
        "2026-10-28 08:00:01 INFO Server started successfully",
        "2026-10-28 08:00:05 INFO Client connected",
    ]
    for index in range(line_count):
        status = 500 if index % 2 == 0 else 404
        lines.append(
            f"2026-10-28 08:{(index // 60) % 60:02d}:{index % 60:02d} "
            f"ERROR HTTP {status} request failed count={index % 5}"
        )
    return f"{TEST_INSTRUCTIONS}\n\nLOG:\n" + "\n".join(lines)


def _pipeline_classification(prompt: str) -> ClassificationResult:
    return classify(prompt, prompt_id="memgate-test")


def _fit_count(prompt, **kwargs):
    return TokenCountResult(
        input_tokens=100,
        context_size=4096,
        safety_margin_tokens=128,
        available_output_tokens=3000,
        reserved_output_tokens=kwargs["reserved_output_tokens"],
        fits=True,
    )


# Acceptance 1: payload is context, never a third clause.
def test_test_prompt_has_two_clauses_and_separate_payload():
    prompt = _log_prompt()

    result = classify(prompt, prompt_id="payload")
    clauses, payload = segment_with_payload(prompt)

    assert len(result.clauses) == 2
    assert len(clauses) == 2
    assert payload.startswith("LOG:")
    assert result.payload == payload
    assert result.payload_token_count > 0
    assert all(clause.payload == payload for clause in result.clauses)
    assert all(clause.payload_token_count == result.payload_token_count
               for clause in result.clauses)
    assert all("2026-10-28" not in clause.text for clause in result.clauses)
    assert sum(clause.token_count for clause in result.clauses) < 100


def test_payload_length_does_not_escalate_instruction_clause():
    prompt = _log_prompt(line_count=600)

    result = classify(prompt, prompt_id="long-payload")

    assert len(result.clauses) == 2
    assert result.payload_token_count > LENGTH_ESCALATION_TOKENS
    first = result.clauses[0]
    assert first.token_count < LENGTH_ESCALATION_TOKENS
    assert first.task_type == "summarization"
    assert first.base_entropy == "low"


# Acceptance 2: code clause override and INT8 routing.
def test_code_clause_is_code_generation_and_routes_to_int8(monkeypatch):
    prompt = _log_prompt()
    result = _pipeline_classification(prompt)
    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)

    assert [clause.task_type for clause in result.clauses] == [
        "summarization",
        "code_generation",
    ]
    code_clause = result.clauses[1]
    assert code_clause.base_entropy == "high"
    assert code_clause.margin > aggregate_module.TIE_CUSHION

    tree = decompose(
        DagNode(
            node_id="root",
            text=prompt,
            intent_type=result.aggregate_label,
            token_length=sum(c.token_count for c in result.clauses),
            payload=result.payload,
            payload_token_count=result.payload_token_count,
        ),
        0,
        prompt,
        pipeline_id="code-route",
        task_type="mixed",
        clause_task_types=[c.task_type for c in result.clauses],
        clause_entropies=[c.base_entropy for c in result.clauses],
        clause_texts=[c.text for c in result.clauses],
        clause_payloads=[c.payload for c in result.clauses],
    )

    assert tree.resolved_via == "decomposed"
    code_node = tree.children[1]
    assert code_node.task_type == "code_generation"
    assert pipeline._engine_for_node(code_node) == "INT8"


# Acceptance 3: deterministic DAG keeps dependency + engine assignment.
def test_test_prompt_dag_has_int4_summary_then_int8_code(monkeypatch):
    prompt = _log_prompt()
    calls = []

    def no_planner(*args, **kwargs):
        raise AssertionError("the clean two-clause test prompt must not call the parser")

    def fake_int4(leaf_prompt, **kwargs):
        calls.append(("INT4", kwargs["purpose"], leaf_prompt))
        return GenerationResult(
            response="HTTP 500 occurred 50 times and HTTP 404 occurred 50 times."
        )

    def fake_int8(leaf_prompt, **kwargs):
        calls.append(("INT8", kwargs["purpose"], leaf_prompt))
        if kwargs["purpose"] == "leaf":
            return GenerationResult(response="```python\nprint('parse logs')\n```")
        return GenerationResult(
            response=(
                "Summary: HTTP 500 occurred 50 times and HTTP 404 occurred 50 times.\n"
                "```python\nprint('parse logs')\n```"
            )
        )

    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(decompose_module, "call_int4_engine", no_planner)
    monkeypatch.setattr(pipeline, "generate_int4", fake_int4)
    monkeypatch.setattr(pipeline, "generate_int8", fake_int8)
    monkeypatch.setattr(pipeline, "count_int8_tokens", _fit_count)

    result = pipeline.run_pipeline(prompt, pipeline_id="dag-both")

    assert [child.task_type for child in result.tree.children] == [
        "summarization",
        "code_generation",
    ]
    summary, code = result.tree.children
    assert pipeline._engine_for_node(summary) == "INT4"
    assert pipeline._engine_for_node(code) == "INT8"
    assert code.dependencies == [summary.node_id]
    assert [task.engine for task in result.task_results] == ["INT4", "INT8"]

    summary_prompt = next(
        prompt_text
        for engine, purpose, prompt_text in calls
        if engine == "INT4" and purpose == "leaf"
    )
    code_prompt = next(
        prompt_text
        for engine, purpose, prompt_text in calls
        if engine == "INT8" and purpose == "leaf"
    )
    assert "http_status_counts" in summary_prompt
    assert '"404": 50' in summary_prompt
    assert '"500": 50' in summary_prompt
    assert "LOG:" in code_prompt
    assert "HTTP 500 occurred 50 times" in code_prompt


def test_parser_missing_code_node_falls_back_monolithically(monkeypatch, caplog):
    prompt = _log_prompt()
    classification = _pipeline_classification(prompt)
    planner_calls = []

    def missing_code_planner(node_text, node_id, request_id=None, **kwargs):
        planner_calls.append(request_id)
        return {
            "status": 200,
            "model": "test",
            "clause_id": node_id,
            "dag": {
                "nodes": [
                    {
                        "node_id": "summarize_log",
                        "text": "Summarize the server log",
                        "intent_type": "simple",
                        "token_length": 5,
                        "atomic": True,
                    },
                    {
                        "node_id": "extract_error_types",
                        "text": "Extract the error types",
                        "intent_type": "simple",
                        "token_length": 4,
                        "atomic": True,
                    },
                ],
                "edges": [{"from": "summarize_log", "to": "extract_error_types"}],
            },
        }

    fallback_calls = []

    def fake_fallback(fallback_prompt, **kwargs):
        fallback_calls.append((fallback_prompt, kwargs))
        return GenerationResult(response="monolithic fallback answer")

    monkeypatch.setenv("ROUGE_DETERMINISTIC_DAG", "0")
    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(decompose_module, "call_int4_engine", missing_code_planner)
    monkeypatch.setattr(decompose_module, "generate_int8", fake_fallback)

    root = DagNode(
        node_id="root",
        text=prompt,
        intent_type=classification.aggregate_label,
        token_length=sum(c.token_count for c in classification.clauses),
        payload=classification.payload,
        payload_token_count=classification.payload_token_count,
    )
    with caplog.at_level(logging.WARNING, logger="DAG.decompose"):
        result = decompose(
            root,
            0,
            prompt,
            pipeline_id="missing-code",
            task_type="mixed",
            clause_task_types=[c.task_type for c in classification.clauses],
            clause_entropies=[c.base_entropy for c in classification.clauses],
            clause_texts=[c.text for c in classification.clauses],
            clause_payloads=[c.payload for c in classification.clauses],
        )

    assert result.resolved_via == "int8_fallback"
    assert "coverage validation failed" in result.failure_reason
    assert "code_generation" in result.failure_reason
    assert len(fallback_calls) == 1
    assert fallback_calls[0][0] == prompt
    assert "coverage validation failed" in caplog.text
    assert len(planner_calls) == 1  # no repair burn after a valid but incomplete DAG


def test_parser_paraphrases_are_restored_to_original_clauses(monkeypatch):
    prompt = _log_prompt()
    classification = _pipeline_classification(prompt)

    def paraphrasing_planner(node_text, node_id, request_id=None, **kwargs):
        return {
            "status": 200,
            "model": "test",
            "clause_id": node_id,
            "dag": {
                "nodes": [
                    {
                        "node_id": "summary",
                        "text": "summarize the log",
                        "intent_type": "simple",
                        "token_length": 3,
                        "atomic": True,
                    },
                    {
                        "node_id": "code",
                        "text": "write Python code to parse the log and flag errors",
                        "intent_type": "complex",
                        "token_length": 8,
                        "atomic": True,
                    },
                ],
                "edges": [{"from": "summary", "to": "code"}],
            },
        }

    monkeypatch.setenv("ROUGE_DETERMINISTIC_DAG", "0")
    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(decompose_module, "call_int4_engine", paraphrasing_planner)

    root = DagNode(
        node_id="root",
        text=prompt,
        intent_type=classification.aggregate_label,
        token_length=sum(c.token_count for c in classification.clauses),
        payload=classification.payload,
        payload_token_count=classification.payload_token_count,
    )
    result = decompose(
        root,
        0,
        prompt,
        pipeline_id="paraphrase",
        task_type="mixed",
        clause_task_types=[c.task_type for c in classification.clauses],
        clause_entropies=[c.base_entropy for c in classification.clauses],
        clause_texts=[c.text for c in classification.clauses],
        clause_payloads=[c.payload for c in classification.clauses],
    )

    assert result.resolved_via == "decomposed"
    assert [child.text for child in result.children] == [
        classification.clauses[0].text,
        classification.clauses[1].text,
    ]
    assert [child.task_type for child in result.children] == [
        "summarization",
        "code_generation",
    ]
    assert result.children[1].dependencies == [result.children[0].node_id]
    assert all(child.payload == classification.payload for child in result.children)


# Acceptance 4: the meeting prompt still splits exactly as before.
def test_meeting_extract_then_recap_still_has_two_clauses():
    prompt = "Extract the action items. Then provide a brief recap of the meeting"

    assert segment(prompt) == [
        "Extract the action items.",
        "provide a brief recap of the meeting",
    ]
    result = classify(prompt, prompt_id="meeting")
    assert len(result.clauses) == 2
    assert [clause.task_type for clause in result.clauses] == [
        "extraction",
        "summarization",
    ]
    assert result.aggregate_label == "mixed_intent"


# Acceptance 5: a margin below the tie cushion is never low-entropy.
def test_margin_below_tie_cushion_is_conservative(monkeypatch):
    monkeypatch.setattr(
        aggregate_module,
        "_load_bank",
        lambda: {
            "summarization": [("sum", [1.0, 0.0])],
            "extraction": [("ext", [0.95, 0.3122498999])],
        },
    )
    monkeypatch.setattr(aggregate_module, "get_backend", lambda: "minilm")
    monkeypatch.setattr(
        aggregate_module,
        "embed_many",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )

    result = aggregate_module.classify("Summarize this report.")
    clause = result.clauses[0]

    assert clause.margin < aggregate_module.TIE_CUSHION
    assert clause.confidence < 1.0
    assert clause.base_entropy == "high"
    assert not (
        clause.task_type in {"summarization", "extraction"}
        and clause.base_entropy == "low"
    )


# Acceptance 6: comma-spliced three-deliverable prompt is stable.
def test_comma_spliced_prompt_is_three_typed_clauses():
    prompt = (
        "Extract all emails from the logs, write a script that validates them, "
        "summarize what you found."
    )

    result = classify(prompt, prompt_id="comma-spliced")

    assert len(result.clauses) == 3
    assert [clause.task_type for clause in result.clauses] == [
        "extraction",
        "code_generation",
        "summarization",
    ]
    assert result.aggregate_label == "mixed_intent"


# Bug 4a: an empty leaf is surfaced and replaced by a monolithic answer.
@pytest.mark.parametrize("empty_response", ["", "  \n\t "])
def test_empty_leaf_response_falls_back_to_monolithic_int8(
    monkeypatch, empty_response
):
    tree = decompose_module.DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=4,
        depth=0,
        resolved_via="decomposed",
        children=[
            decompose_module.DecompNode(
                "root_n1", "first task", "simple", 2, 1,
                resolved_via="leaf", task_type="summarization",
            ),
            decompose_module.DecompNode(
                "root_n2", "second task", "simple", 2, 1,
                resolved_via="leaf", task_type="summarization",
            ),
        ],
    )
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: _pipeline_classification(
            "Summarize the report and also list the errors."
        )
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    calls = []

    def fake_generate(generation_prompt, **kwargs):
        calls.append((generation_prompt, kwargs))
        if kwargs["purpose"] == "leaf":
            return GenerationResult(response=empty_response)
        return GenerationResult(response="complete monolithic answer")

    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)

    result = pipeline.run_pipeline("test prompt", pipeline_id="empty-leaf")

    assert result.final_answer == "complete monolithic answer"
    assert len(result.task_results) == 1
    assert result.task_results[0].resolved_via == "empty_result_fallback"
    assert result.task_results[0].engine == "INT8"
    assert any(
        "empty leaf response" in warning for warning in result.warnings
    )
    assert any(
        kwargs["purpose"] == "empty_result_fallback"
        for _prompt, kwargs in calls
    )


def test_any_empty_leaf_discards_partial_results(monkeypatch):
    tree = decompose_module.DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=4,
        depth=0,
        resolved_via="decomposed",
        children=[
            decompose_module.DecompNode(
                "root_n1", "first task", "simple", 2, 1,
                resolved_via="leaf", task_type="summarization",
            ),
            decompose_module.DecompNode(
                "root_n2", "second task", "simple", 2, 1,
                resolved_via="leaf", task_type="summarization",
            ),
        ],
    )
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: _pipeline_classification(
            "Summarize the report and also list the errors."
        )
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    responses = iter(["", "partial answer"])

    def fake_generate(generation_prompt, **kwargs):
        if kwargs["purpose"] == "leaf":
            return GenerationResult(response=next(responses))
        return GenerationResult(response="complete monolithic answer")

    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)

    result = pipeline.run_pipeline("test prompt", pipeline_id="mixed-empty")

    assert result.final_answer == "complete monolithic answer"
    assert len(result.task_results) == 1
    assert result.task_results[0].resolved_via == "empty_result_fallback"
    assert result.task_results[0].response == "complete monolithic answer"


def test_leaf_execution_error_is_explicit(monkeypatch):
    tree = decompose_module.DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="complex",
        token_length=4,
        depth=0,
        resolved_via="decomposed",
        children=[
            decompose_module.DecompNode(
                "root_n1", "first task", "simple", 2, 1,
                resolved_via="leaf", task_type="summarization",
            )
        ],
    )
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: _pipeline_classification(
            "Summarize the report."
        )
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)

    def fail_generate(*args, **kwargs):
        raise RuntimeError("engine unavailable")

    monkeypatch.setattr(pipeline, "generate_int4", fail_generate)
    monkeypatch.setattr(pipeline, "generate_int8", fail_generate)

    with pytest.raises(
        pipeline.PipelineExecutionError,
        match="leaf execution failed: root_n1: engine unavailable",
    ):
        pipeline.run_pipeline("test prompt", pipeline_id="leaf-error")


@pytest.mark.parametrize(
    "prompt",
    [
        "Fix this code:\n```python\nprint('broken')\n```",
        "Summarize the text below: The server failed twice.",
        "Extract the errors from the following: ERROR one; ERROR two",
        "Summarize these events.\n"
        "2026-10-28 08:00:01 INFO started\n"
        "2026-10-28 08:00:02 ERROR failed\n"
        "2026-10-28 08:00:03 ERROR failed",
    ],
)
def test_payload_markers_and_log_runs_are_not_clauses(prompt):
    clauses, payload = segment_with_payload(prompt)

    assert len(clauses) == 1
    assert payload
    assert all("```" not in clause for clause in clauses)
    assert all("2026-10-28" not in clause for clause in clauses)


def test_tie_cushion_entropy_propagates_to_dag_engine(monkeypatch):
    prompt = "Summarize the report. Then write a Python check."
    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(
        decompose_module,
        "call_int4_engine",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("deterministic split must not call the parser")
        ),
    )

    result = decompose(
        DagNode(
            node_id="root",
            text=prompt,
            intent_type="mixed_intent",
            token_length=12,
        ),
        0,
        prompt,
        pipeline_id="tie-dag",
        task_type="mixed",
        clause_task_types=["summarization", "code_generation"],
        clause_entropies=["high", "high"],
        clause_texts=["Summarize the report.", "write a Python check."],
        clause_payloads=["", ""],
    )

    assert result.resolved_via == "decomposed"
    summary = result.children[0]
    assert summary.task_type == "summarization"
    assert summary.intent_type == "complex"
    assert pipeline._engine_for_node(summary) == "INT8"


def test_count_facts_can_be_disabled_to_escalate(monkeypatch):
    monkeypatch.setenv("ROUGE_COUNT_FACTS", "0")
    node = decompose_module.DecompNode(
        node_id="n1",
        text="Summarize the failures and their frequency.",
        intent_type="simple",
        token_length=8,
        depth=1,
        resolved_via="leaf",
        task_type="summarization",
        payload="ERROR failed\nERROR failed\nINFO ok",
    )

    assert pipeline._counting_needs_int8(node) is True
    assert pipeline._engine_for_node(node) == "INT8"


@pytest.mark.parametrize(
    "prompt",
    [
        "Write a poem about code",
        "Write a short story about a Python script that comes alive",
        "Write a blog post about code review",
        "Generate a report about code quality",
        "Create a summary of this code",
    ],
)
def test_code_override_does_not_capture_prose_topics(prompt):
    result = classify(prompt, prompt_id="prose-topic")

    assert result.clauses[0].task_type != "code_generation"


def test_code_override_still_captures_explicit_code_deliverable():
    result = classify(
        "Write a Python script that parses this log and flags errors.",
        prompt_id="explicit-code",
    )

    assert result.clauses[0].task_type == "code_generation"


def test_fiction_about_a_code_topic_stays_creative():
    result = classify(
        "Write a short story about a Python script that comes alive.",
        prompt_id="fiction-code",
    )

    assert result.clauses[0].task_type == "creative_writing"


def test_http_protocol_version_status_is_counted():
    facts = pipeline._count_facts(
        "HTTP/1.1 500 failed\nHTTP/1.1 500 failed"
    )

    assert 'http_status_counts={"500": 2}' in facts


def test_counting_uses_matching_fact_metric():
    node = decompose_module.DecompNode(
        node_id="n1",
        text="Count the HTTP status codes.",
        intent_type="simple",
        token_length=6,
        depth=1,
        resolved_via="leaf",
        task_type="summarization",
        payload="HTTP/1.1 500 failed\nHTTP/1.1 500 failed",
    )

    assert pipeline._counting_needs_int8(node) is False
    assert pipeline._engine_for_node(node) == "INT4"


@pytest.mark.parametrize(
    ("text", "payload"),
    [
        ("Count the HTTP status codes.", "request failed\nrequest failed"),
        ("Count the number of requests.", "ERROR failed\nERROR failed"),
        ("Count the error types.", "ERROR timeout\nERROR disk"),
    ],
)
def test_counting_without_matching_metric_escalates(text, payload):
    node = decompose_module.DecompNode(
        node_id="n1",
        text=text,
        intent_type="simple",
        token_length=6,
        depth=1,
        resolved_via="leaf",
        task_type="summarization",
        payload=payload,
    )

    assert pipeline._counting_needs_int8(node) is True
    assert pipeline._engine_for_node(node) == "INT8"

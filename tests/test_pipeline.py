from __future__ import annotations

import importlib
import json
import threading

import pytest
from pydantic import ValidationError

import pipeline
from classifier.contracts import ClassificationResult, Clause
from DAG.dag_models import DagNode, DagValidationError, validate_dag_response
from DAG.decompose import (
    DecompNode,
    GenerationResult,
    TokenCountResult,
    decompose,
    needs_further_decomposition,
)

decompose_module = importlib.import_module("DAG.decompose")


def classification(label: str) -> ClassificationResult:
    entropy = "low" if label == "simple" else "high"
    return ClassificationResult(
        prompt_id="test",
        clauses=[
            Clause(
                id=1,
                text="test prompt",
                task_type="summarization" if label == "simple" else "code_generation",
                confidence=0.9,
                margin=0.5,
                token_count=3,
                base_entropy=entropy,
            )
        ],
        aggregate_label=label,
        segmentation_method="sentence_split_conjunction",
    )


def test_dag_uses_classifier_labels():
    simple = DagNode(node_id="n1", text="summarize", intent_type="simple", token_length=3)
    complex_node = DagNode(node_id="n2", text="write code", intent_type="complex", token_length=3)

    assert not needs_further_decomposition(simple)
    assert needs_further_decomposition(complex_node)
    with pytest.raises(ValidationError):
        DagNode(node_id="old", text="legacy", intent_type="single_intent", token_length=1)


def test_atomic_complex_node_is_not_decomposed(monkeypatch):
    node = DagNode(
        node_id="story",
        text="Write a complete story about discipline",
        intent_type="complex",
        token_length=8,
        atomic=True,
    )
    monkeypatch.setattr(
        decompose_module,
        "call_int4_engine",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("atomic tasks must not be decomposed")
        ),
    )

    result = decompose(node, 1, node.text, pipeline_id="atomic")

    assert result.resolved_via == "leaf"
    assert result.atomic is True


def test_dag_rejects_more_than_four_planned_nodes():
    payload = {
        "status": 200,
        "model": "test",
        "clause_id": "root",
        "dag": {
            "nodes": [
                {
                    "node_id": f"n{index}",
                    "text": f"task {index}",
                    "intent_type": "simple",
                    "token_length": 2,
                    "atomic": True,
                }
                for index in range(5)
            ],
            "edges": [],
        },
    }

    with pytest.raises(DagValidationError, match="schema validation failed"):
        validate_dag_response(payload)


def test_single_leaf_is_returned_without_synthesis(monkeypatch):
    monkeypatch.setattr(pipeline, "classify", lambda *args, **kwargs: classification("simple"))
    monkeypatch.setattr(
        pipeline,
        "decompose",
        lambda *args, **kwargs: DecompNode(
            node_id="root",
            text="test prompt",
            intent_type="simple",
            token_length=3,
            depth=0,
            resolved_via="leaf",
        ),
    )
    calls = []

    def fake_int8(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return GenerationResult(response="leaf answer", input_tokens=10, generated_tokens=3)

    monkeypatch.setattr(pipeline, "generate_int8", fake_int8)
    monkeypatch.setattr(pipeline, "generate_int4", fake_int8)

    result = pipeline.run_pipeline("test prompt", pipeline_id="run1")

    assert result.final_answer == "leaf answer"
    assert len(calls) == 1
    assert calls[0][1]["purpose"] == "leaf"


@pytest.fixture
def fix_concat_off(monkeypatch):
    monkeypatch.setenv("ROUGE_FIX_CONCAT", "0")


@pytest.mark.usefixtures("fix_concat_off")
def test_multiple_leaves_are_synthesized_in_order(monkeypatch):
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=3,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "first task", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "second task", "simple", 2, 1, resolved_via="leaf"),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    calls = []
    leaf_texts = [
        "The forest holds tall oak trees.",
        "Rivers run to the open ocean.",
    ]

    def fake_int8(prompt, **kwargs):
        calls.append((prompt, kwargs))
        if kwargs["purpose"] == "synthesis":
            return GenerationResult(response="Forests hold oak trees; rivers run to the ocean.")
        return GenerationResult(response=leaf_texts.pop(0))

    monkeypatch.setattr(pipeline, "generate_int8", fake_int8)
    monkeypatch.setattr(pipeline, "generate_int4", fake_int8)
    monkeypatch.setattr(
        pipeline,
        "count_int8_tokens",
        lambda *args, **kwargs: TokenCountResult(100, 2048, 128, 1820, 512, True),
    )

    monkeypatch.setenv("ROUGE_SKIP_SYNTHESIS", "0")
    result = pipeline.run_pipeline("test prompt", pipeline_id="run2")

    assert result.final_answer == "Forests hold oak trees; rivers run to the ocean."
    assert [call[1]["purpose"] for call in calls] == ["leaf", "leaf", "synthesis"]
    assert calls[2][0].index("first task") < calls[2][0].index("second task")


@pytest.mark.usefixtures("fix_concat_off")
def test_dependency_output_is_given_to_downstream_task(monkeypatch):
    monkeypatch.setenv("ROUGE_SYNTHESIS_POLICY", "always")
    prompt = (
        "Give me a story on discipline and extract key points on it and how to "
        "implement it in our daily lives"
    )
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text=prompt,
        intent_type="mixed_intent",
        token_length=24,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode(
                "root_n1",
                "Write a complete short story illustrating discipline",
                "complex",
                10,
                1,
                atomic=True,
                resolved_via="leaf",
            ),
            DecompNode(
                "root_n2",
                "Extract the key lessons from the generated story",
                "simple",
                9,
                1,
                atomic=True,
                dependencies=["root_n1"],
                resolved_via="leaf",
            ),
            DecompNode(
                "root_n3",
                "Turn those lessons into practical daily actions",
                "simple",
                8,
                1,
                atomic=True,
                dependencies=["root_n1", "root_n2"],
                resolved_via="leaf",
            ),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    leaf_prompts = []

    def fake_generate(generation_prompt, **kwargs):
        if kwargs["purpose"] == "leaf":
            leaf_prompts.append(generation_prompt)
            if len(leaf_prompts) == 1:
                return GenerationResult(response="Maya practiced every dawn until she succeeded.")
            if len(leaf_prompts) == 2:
                assert "Maya practiced every dawn" in generation_prompt
                return GenerationResult(response="Consistency matters more than motivation.")
            assert "Consistency matters more than motivation" in generation_prompt
            return GenerationResult(response="Choose one habit and practice it daily.")
        assert kwargs["purpose"] == "synthesis"
        assert "Maya practiced every dawn" in generation_prompt
        assert kwargs["max_tokens"] == 1024
        assert "stories" in kwargs["system_prompt"]
        return GenerationResult(
            response="Story: Maya practiced every dawn until she succeeded. "
            "Key points: Consistency matters more than motivation. "
            "Daily actions: Choose one habit and practice it daily."
        )

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)
    monkeypatch.setattr(
        pipeline,
        "count_int8_tokens",
        lambda *args, **kwargs: TokenCountResult(300, 4096, 128, 3668, 1024, True),
    )

    result = pipeline.run_pipeline(prompt, pipeline_id="discipline")

    assert len(result.task_results) == 3
    assert len(leaf_prompts) == 3
    assert result.final_answer.startswith("Story")


def test_fallback_response_is_reused(monkeypatch):
    monkeypatch.setattr(pipeline, "classify", lambda *args, **kwargs: classification("complex"))
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="complex",
        token_length=3,
        depth=0,
        resolved_via="int8_fallback",
        response="already answered",
        failure_reason="invalid DAG",
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)

    def unexpected_call(*args, **kwargs):
        raise AssertionError("the stored fallback response must not be executed again")

    monkeypatch.setattr(pipeline, "generate_int8", unexpected_call)

    result = pipeline.run_pipeline("test prompt", pipeline_id="run3")

    assert result.final_answer == "already answered"
    assert result.task_results[0].response == "already answered"
    assert "invalid DAG" in result.warnings[0]


def test_missing_fallback_response_is_a_pipeline_error(monkeypatch):
    monkeypatch.setattr(pipeline, "classify", lambda *args, **kwargs: classification("complex"))
    monkeypatch.setattr(
        pipeline,
        "decompose",
        lambda *args, **kwargs: DecompNode(
            node_id="root",
            text="test prompt",
            intent_type="complex",
            token_length=3,
            depth=0,
            resolved_via="int8_fallback",
            failure_reason="INT4 and INT8 unavailable",
        ),
    )

    with pytest.raises(pipeline.PipelineExecutionError, match="INT4 and INT8 unavailable"):
        pipeline.run_pipeline("test prompt", pipeline_id="run4")


def test_decompose_stores_fallback_response(monkeypatch):
    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(
        decompose_module,
        "call_int4_engine",
        lambda *args, **kwargs: {"not": "a valid DAG response"},
    )
    fallback_calls = []

    def fake_fallback(*args, **kwargs):
        fallback_calls.append((args, kwargs))
        return GenerationResult(response="fallback answer")

    monkeypatch.setattr(decompose_module, "generate_int8", fake_fallback)
    root = DagNode(
        node_id="root",
        text="write a program",
        intent_type="complex",
        token_length=4,
    )

    result = decompose(root, 0, "write a program", pipeline_id="run5")

    assert result.resolved_via == "int8_fallback"
    assert result.response == "fallback answer"
    assert result.failure_reason
    assert len(fallback_calls) == 1
    assert fallback_calls[0][1]["system_prompt"] == decompose_module.FALLBACK_SYSTEM_PROMPT
    assert fallback_calls[0][1]["max_tokens"] == 1024


def test_planner_schema_example_has_known_edge_endpoints():
    prompt = decompose_module.INT4_DAG_SYSTEM_PROMPT

    assert '"node_id": "n0"' in prompt
    assert '"node_id": "n1"' in prompt
    assert '"from": "n0", "to": "n1"' in prompt


def test_decompose_preserves_topological_dependencies(monkeypatch):
    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(
        decompose_module,
        "call_int4_engine",
        lambda *args, **kwargs: {
            "status": 200,
            "model": "test",
            "clause_id": "root",
            "dag": {
                "nodes": [
                    {
                        "node_id": "story",
                        "text": "Write a short story about discipline",
                        "intent_type": "complex",
                        "token_length": 8,
                        "atomic": False,
                    },
                    {
                        "node_id": "lessons",
                        "text": "Extract lessons from the generated story",
                        "intent_type": "simple",
                        "token_length": 7,
                        "atomic": True,
                    },
                ],
                "edges": [{"from": "story", "to": "lessons"}],
            },
        },
    )
    monkeypatch.setattr(
        decompose_module,
        "classify",
        lambda *args, **kwargs: classification("complex"),
    )
    root = DagNode(
        node_id="root",
        text="Summarize the report; the appendix numbers look suspicious.",
        intent_type="mixed_intent",
        token_length=9,
    )

    result = decompose(root, 0, root.text, pipeline_id="dependencies")

    assert [child.node_id for child in result.children] == [
        "root_story",
        "root_lessons",
    ]
    assert result.children[0].dependencies == []
    assert result.children[1].dependencies == ["root_story"]
    assert all(child.resolved_via == "leaf" for child in result.children)
    assert result.children[0].atomic is True


@pytest.mark.usefixtures("fix_concat_off")
def test_oversized_synthesis_uses_hierarchical_reduction(monkeypatch):
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=3,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "first task", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "second task", "simple", 2, 1, resolved_via="leaf"),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    calls = []

    def fake_generate(prompt, **kwargs):
        calls.append(kwargs["purpose"])
        if kwargs["purpose"] == "reduction":
            return GenerationResult(response="short summary", generated_tokens=20)
        if kwargs["purpose"] == "synthesis":
            return GenerationResult(
                response="Apples are red fruits; cars burn fuel.", generated_tokens=30
            )
        if sum(1 for purpose in calls if purpose == "leaf") <= 1:
            return GenerationResult(
                response="Apples are red fruits that grow on trees.", generated_tokens=500
            )
        return GenerationResult(
            response="Cars have engines that burn fuel.", generated_tokens=500
        )

    def fake_count(prompt, **kwargs):
        is_original_only = '"ordered_task_results": []' in prompt
        is_reduced = "short summary" in prompt
        is_intermediate = kwargs["system_prompt"] == pipeline.REDUCTION_SYSTEM_PROMPT
        fits = is_original_only or is_reduced or is_intermediate
        return TokenCountResult(
            input_tokens=500 if fits else 1800,
            context_size=2048,
            safety_margin_tokens=128,
            available_output_tokens=1420 if fits else 120,
            reserved_output_tokens=kwargs["reserved_output_tokens"],
            fits=fits,
        )

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)
    monkeypatch.setattr(pipeline, "count_int8_tokens", fake_count)

    monkeypatch.setenv("ROUGE_SKIP_SYNTHESIS", "0")
    result = pipeline.run_pipeline("test prompt", pipeline_id="run6")

    assert result.final_answer == "Apples are red fruits; cars burn fuel."
    assert result.synthesis_rounds == 1
    assert calls == ["leaf", "leaf", "reduction", "synthesis"]
    assert "hierarchical reduction" in result.warnings[0]


def test_leaf_limit_bypasses_individual_execution(monkeypatch):
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=3,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode(
                f"root_n{i}", f"task {i}", "simple", 2, 1, resolved_via="leaf"
            )
            for i in range(pipeline.MAX_EXECUTABLE_LEAVES + 1)
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    calls = []

    def fake_generate(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return GenerationResult(response="direct bounded answer")

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)

    result = pipeline.run_pipeline("test prompt", pipeline_id="run7")

    assert result.final_answer == "direct bounded answer"
    assert len(calls) == 1
    assert calls[0][1]["purpose"] == "leaf_limit_fallback"
    assert f"{pipeline.MAX_EXECUTABLE_LEAVES + 1} leaves" in result.warnings[0]
    assert f"{pipeline.MAX_EXECUTABLE_LEAVES}-leaf limit" in result.warnings[0]


def test_synthesis_rejects_original_prompt_that_cannot_fit(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "count_int8_tokens",
        lambda *args, **kwargs: TokenCountResult(1800, 2048, 128, 120, 512, False),
    )

    with pytest.raises(
        pipeline.PipelineExecutionError,
        match="original prompt cannot fit",
    ):
        pipeline._synthesize(
            "oversized original",
            [pipeline.TaskResult("n1", "task", "answer", "leaf")],
            "run8",
        )


def test_trivial_unknown_prompt_skips_decomposition(monkeypatch):
    trivial = ClassificationResult(
        prompt_id="greet",
        clauses=[
            Clause(
                id=1,
                text="Hi there",
                task_type="unknown",
                confidence=0.19,
                margin=0.02,
                token_count=2,
                base_entropy="high",
            )
        ],
        aggregate_label="complex",
        segmentation_method="sentence_split_conjunction",
    )
    monkeypatch.setattr(pipeline, "classify", lambda *args, **kwargs: trivial)
    monkeypatch.setattr(
        pipeline,
        "decompose",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("trivial prompts must not be decomposed")
        ),
    )
    calls = []

    def fake_int8(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return GenerationResult(response="Hello! How can I help?")

    monkeypatch.setattr(pipeline, "generate_int4", fake_int8)

    result = pipeline.run_pipeline("Hi there", pipeline_id="greet1")

    assert result.final_answer == "Hello! How can I help?"
    assert len(calls) == 1
    assert calls[0][1]["purpose"] == "trivial_direct"
    assert result.task_results[0].resolved_via == "trivial_direct"
    assert result.task_results[0].engine == "INT4"
    assert result.tree.resolved_via == "leaf"
    assert "without decomposition" in result.warnings[0]


def test_untyped_prompt_goes_direct_int8(monkeypatch):
    untyped = ClassificationResult(
        prompt_id="ev",
        clauses=[
            Clause(
                id=index,
                text=f"untyped clause {index}",
                task_type="unknown",
                confidence=0.3,
                margin=0.02,
                token_count=20,
                base_entropy="high",
            )
            for index in (1, 2)
        ],
        aggregate_label="complex",
        segmentation_method="sentence_split_conjunction",
    )
    monkeypatch.setattr(pipeline, "classify", lambda *args, **kwargs: untyped)
    monkeypatch.setattr(
        pipeline,
        "decompose",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("untyped prompts must not be decomposed")
        ),
    )
    calls = []
    monkeypatch.setattr(
        pipeline,
        "generate_int8",
        lambda *args, **kwargs: (
            calls.append((args, kwargs)),
            GenerationResult(response="direct answer"),
        )[1],
    )
    monkeypatch.setattr(
        pipeline,
        "generate_int4",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("untyped prompts must use INT8, not INT4")
        ),
    )

    result = pipeline.run_pipeline("untyped multi clause prompt", pipeline_id="ev1")

    assert result.final_answer == "direct answer"
    assert len(calls) == 1
    assert calls[0][1]["purpose"] == "untyped_direct"
    assert result.task_results[0].resolved_via == "untyped_direct"
    assert result.task_results[0].engine == "INT8"
    assert "no recognized task type" in result.warnings[0]


def test_planning_call_uses_capped_tokens(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "response": (
                    '{"nodes": [{"node_id": "n0", "text": "do the thing", '
                    '"intent_type": "simple", "token_length": 3, "atomic": true}], '
                    '"edges": []}'
                )
            }

    def fake_post(url, json=None, **kwargs):
        captured.update(json)
        return FakeResponse()

    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(decompose_module.requests, "post", fake_post)
    monkeypatch.setattr(
        decompose_module, "classify", lambda *args, **kwargs: classification("simple")
    )
    root = DagNode(
        node_id="root", text="complex task", intent_type="complex", token_length=4
    )

    result = decompose(root, 0, root.text, pipeline_id="plancap")

    assert captured["max_tokens"] == decompose_module.DAG_PARSE_MAX_TOKENS
    assert captured["grammar"] == decompose_module.DAG_JSON_GRAMMAR
    assert captured["engine"] == "INT4"
    assert result.resolved_via == "decomposed"


def test_known_type_prompt_still_decomposes(monkeypatch):
    monkeypatch.setattr(pipeline, "classify", lambda *args, **kwargs: classification("complex"))
    monkeypatch.setattr(
        pipeline,
        "decompose",
        lambda *args, **kwargs: DecompNode(
            node_id="root",
            text="test prompt",
            intent_type="complex",
            token_length=3,
            depth=0,
            resolved_via="leaf",
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "generate_int8",
        lambda *args, **kwargs: GenerationResult(response="leaf answer"),
    )

    result = pipeline.run_pipeline("test prompt", pipeline_id="run9")

    assert result.final_answer == "leaf answer"
    assert result.task_results[0].resolved_via == "leaf"


@pytest.mark.usefixtures("fix_concat_off")
def test_simple_leaf_uses_int4_and_complex_leaf_uses_int8(monkeypatch):
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=4,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "simple task", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "complex task", "complex", 2, 1, resolved_via="leaf"),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    engines = []

    def fake_simple(prompt, **kwargs):
        engines.append("INT4")
        return GenerationResult(response="simple answer")

    def fake_complex(prompt, **kwargs):
        engines.append("INT8")
        return GenerationResult(response="complex answer")

    monkeypatch.setattr(pipeline, "generate_int4", fake_simple)
    monkeypatch.setattr(pipeline, "generate_int8", fake_complex)
    monkeypatch.setattr(
        pipeline,
        "count_int8_tokens",
        lambda *args, **kwargs: TokenCountResult(100, 2048, 128, 1820, 512, True),
    )

    monkeypatch.setenv("ROUGE_SKIP_SYNTHESIS", "0")
    result = pipeline.run_pipeline("test prompt", pipeline_id="engines")

    assert engines == ["INT4", "INT8", "INT8"]  # simple leaf, complex leaf, synthesis
    assert [task.engine for task in result.task_results] == ["INT4", "INT8"]
    # synthesis of mixed-engine leaves stays on INT8
    assert result.final_generation is not None


def test_simple_creative_leaf_uses_int8(monkeypatch):
    monkeypatch.setattr(pipeline, "classify", lambda *args, **kwargs: classification("simple"))
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="simple",
        token_length=3,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode(
                "root_n1",
                "write a short story",
                "simple",
                2,
                1,
                resolved_via="leaf",
                task_type="creative_writing",
            ),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)

    def unexpected_int4(*args, **kwargs):
        raise AssertionError("creative leaves must not use INT4")

    monkeypatch.setattr(pipeline, "generate_int4", unexpected_int4)
    monkeypatch.setattr(
        pipeline,
        "generate_int8",
        lambda *args, **kwargs: GenerationResult(response="once upon a time"),
    )

    result = pipeline.run_pipeline("test prompt", pipeline_id="creative")

    assert result.final_answer == "once upon a time"
    assert result.task_results[0].engine == "INT8"


def test_decompose_records_child_task_type(monkeypatch):
    creative = ClassificationResult(
        prompt_id="child",
        clauses=[
            Clause(
                id=1,
                text="write a short story",
                task_type="creative_writing",
                confidence=0.8,
                margin=0.3,
                token_count=4,
                base_entropy="low",
            )
        ],
        aggregate_label="simple",
        segmentation_method="sentence_split_conjunction",
    )
    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(
        decompose_module,
        "call_int4_engine",
        lambda *args, **kwargs: {
            "status": 200,
            "model": "test",
            "clause_id": "root",
            "dag": {
                "nodes": [
                    {
                        "node_id": "story",
                        "text": "Write a short family story",
                        "intent_type": "simple",
                        "token_length": 5,
                        "atomic": True,
                    },
                ],
                "edges": [],
            },
        },
    )
    monkeypatch.setattr(decompose_module, "classify", lambda *args, **kwargs: creative)
    root = DagNode(
        node_id="root",
        text="Write a story and extract its lessons",
        intent_type="mixed_intent",
        token_length=9,
    )

    result = decompose(root, 0, root.text, pipeline_id="tasktype")

    assert result.children[0].task_type == "creative_writing"
    assert result.children[0].resolved_via == "leaf"


@pytest.mark.usefixtures("fix_concat_off")
def test_independent_leaves_execute_concurrently(monkeypatch):
    """Two dependency-free leaves must overlap; a sequential loop would
    deadlock the barrier (timeout -> BrokenBarrierError -> test failure)."""
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=4,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "first task", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "second task", "simple", 2, 1, resolved_via="leaf"),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    barrier = threading.Barrier(2, timeout=10)

    def fake_parallel(prompt, **kwargs):
        barrier.wait()
        return GenerationResult(response="parallel answer")

    monkeypatch.setattr(pipeline, "generate_int4", fake_parallel)
    monkeypatch.setattr(
        pipeline,
        "generate_int8",
        lambda *args, **kwargs: GenerationResult(response="combined answer"),
    )
    monkeypatch.setattr(
        pipeline,
        "count_int8_tokens",
        lambda *args, **kwargs: TokenCountResult(100, 2048, 128, 1820, 512, True),
    )

    monkeypatch.setenv("ROUGE_SKIP_SYNTHESIS", "0")
    result = pipeline.run_pipeline("test prompt", pipeline_id="parallel")

    assert result.final_answer == "combined answer"
    assert [task.engine for task in result.task_results] == ["INT4", "INT4"]
    assert [task.response for task in result.task_results] == [
        "parallel answer",
        "parallel answer",
    ]


def test_planning_budget_caps_attempts(monkeypatch):
    tracker = decompose_module.new_attempt_tracker(limit=0)
    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(
        decompose_module,
        "call_int4_engine",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("budget-exhausted nodes must not call the planner")
        ),
    )
    root = DagNode(
        node_id="root", text="complex task", intent_type="complex", token_length=4
    )

    result = decompose(
        root, 0, root.text, pipeline_id="budget", attempt_tracker=tracker
    )

    assert result.resolved_via == "leaf"
    assert tracker["used"] == 0
    assert tracker["capped"] == ["root"]


def test_planning_circuit_breaker_routes_repeat_failures_to_leaves(monkeypatch):
    tracker = decompose_module.new_attempt_tracker()
    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(
        decompose_module,
        "call_int4_engine",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("decomposition repeated the parent task")
        ),
    )
    generate_calls = []
    monkeypatch.setattr(
        decompose_module,
        "generate_int8",
        lambda *args, **kwargs: (
            generate_calls.append(args),
            GenerationResult(response="fallback answer"),
        )[1],
    )

    first = decompose(
        DagNode(node_id="n1", text="task one", intent_type="complex", token_length=3),
        0,
        "task one",
        pipeline_id="breaker",
        attempt_tracker=tracker,
    )
    second = decompose(
        DagNode(node_id="n2", text="task two", intent_type="complex", token_length=3),
        0,
        "task two",
        pipeline_id="breaker",
        attempt_tracker=tracker,
    )

    assert first.resolved_via == "int8_fallback"
    assert second.resolved_via == "leaf"
    assert tracker["breaker"] == ["n2"]
    assert len(generate_calls) == 1


def test_pipeline_warns_on_capped_planning(monkeypatch):
    monkeypatch.setattr(pipeline, "classify", lambda *args, **kwargs: classification("complex"))

    def fake_decompose(*args, **kwargs):
        kwargs["attempt_tracker"]["capped"].append("root")
        return DecompNode(
            node_id="root",
            text="test prompt",
            intent_type="complex",
            token_length=3,
            depth=0,
            resolved_via="leaf",
        )

    monkeypatch.setattr(pipeline, "decompose", fake_decompose)
    monkeypatch.setattr(
        pipeline,
        "generate_int8",
        lambda *args, **kwargs: GenerationResult(response="leaf answer"),
    )

    result = pipeline.run_pipeline("test prompt", pipeline_id="capwarn")

    assert any("Planning budget" in warning for warning in result.warnings)


def test_simple_code_leaf_uses_int8(monkeypatch):
    monkeypatch.setattr(pipeline, "classify", lambda *args, **kwargs: classification("complex"))
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="complex",
        token_length=4,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode(
                "root_n1",
                "write a function",
                "simple",
                2,
                1,
                resolved_via="leaf",
                task_type="code_generation",
            ),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)

    def unexpected_int4(*args, **kwargs):
        raise AssertionError("code leaves must not use INT4")

    monkeypatch.setattr(pipeline, "generate_int4", unexpected_int4)
    monkeypatch.setattr(
        pipeline,
        "generate_int8",
        lambda *args, **kwargs: GenerationResult(response="def f(): ..."),
    )

    result = pipeline.run_pipeline("test prompt", pipeline_id="codeleaf")

    assert result.final_answer == "def f(): ..."
    assert result.task_results[0].engine == "INT8"


def test_single_clause_creative_root_uses_int8(monkeypatch):
    creative = ClassificationResult(
        prompt_id="story",
        clauses=[
            Clause(
                id=1,
                text="Tell me a story about a dragon",
                task_type="creative_writing",
                confidence=0.8,
                margin=0.3,
                token_count=6,
                base_entropy="low",
            )
        ],
        aggregate_label="simple",
        segmentation_method="sentence_split_conjunction",
    )
    monkeypatch.setattr(pipeline, "classify", lambda *args, **kwargs: creative)

    seen = {}

    def fake_decompose(*args, **kwargs):
        seen.update(kwargs)
        return DecompNode(
            node_id="root",
            text="Tell me a story about a dragon",
            intent_type="simple",
            token_length=6,
            depth=0,
            resolved_via="leaf",
            task_type=kwargs.get("task_type", "unknown"),
        )

    monkeypatch.setattr(pipeline, "decompose", fake_decompose)

    def unexpected_int4(*args, **kwargs):
        raise AssertionError("creative roots must not use INT4")

    monkeypatch.setattr(pipeline, "generate_int4", unexpected_int4)
    monkeypatch.setattr(
        pipeline,
        "generate_int8",
        lambda *args, **kwargs: GenerationResult(response="once upon a time"),
    )

    result = pipeline.run_pipeline("Tell me a story about a dragon", pipeline_id="storyroot")

    assert seen.get("task_type") == "creative_writing"
    assert result.final_answer == "once upon a time"
    assert result.task_results[0].engine == "INT8"


@pytest.mark.usefixtures("fix_concat_off")
def test_synthesis_rescue_concatenates_dropped_lists(monkeypatch):
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=4,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "list cars", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "compare engines", "simple", 2, 1, resolved_via="leaf"),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)

    leaves = iter(["1. Toyota Corolla\n2. Honda Civic", "Engines vary by model."])

    def fake_generate(prompt, **kwargs):
        if kwargs["purpose"] == "synthesis":
            return GenerationResult(response="Cars differ in performance overall.")
        return GenerationResult(response=next(leaves))

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)
    monkeypatch.setattr(
        pipeline,
        "count_int8_tokens",
        lambda *args, **kwargs: TokenCountResult(100, 2048, 128, 1820, 512, True),
    )

    monkeypatch.setenv("ROUGE_SKIP_SYNTHESIS", "0")
    result = pipeline.run_pipeline("test prompt", pipeline_id="rescue")

    assert "Toyota Corolla" in result.final_answer
    assert "Honda Civic" in result.final_answer
    assert any("concatenated leaf" in warning for warning in result.warnings)


@pytest.mark.usefixtures("fix_concat_off")
def test_synthesis_kept_when_items_preserved(monkeypatch):
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=4,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "list cars", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "compare engines", "simple", 2, 1, resolved_via="leaf"),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    leaves = iter(["1. Toyota Corolla\n2. Honda Civic", "Engines vary by model."])

    def fake_generate(prompt, **kwargs):
        if kwargs["purpose"] == "synthesis":
            return GenerationResult(
                response="Top picks: 1. Toyota Corolla, 2. Honda Civic. Engines vary."
            )
        return GenerationResult(response=next(leaves))

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)
    monkeypatch.setattr(
        pipeline,
        "count_int8_tokens",
        lambda *args, **kwargs: TokenCountResult(100, 2048, 128, 1820, 512, True),
    )

    monkeypatch.setenv("ROUGE_SKIP_SYNTHESIS", "0")
    result = pipeline.run_pipeline("test prompt", pipeline_id="kept")

    assert result.final_answer.startswith("Top picks:")
    assert not any("concatenated leaf" in warning for warning in result.warnings)


def test_synthesis_prompt_requires_verbatim_deliverables():
    assert "stories" in pipeline.SYNTHESIS_SYSTEM_PROMPT
    assert "verbatim" in pipeline.SYNTHESIS_SYSTEM_PROMPT


def test_leaf_prompt_requires_concrete_specifics():
    assert "concrete specifics" in pipeline.LEAF_SYSTEM_PROMPT


def test_leaf_system_prompt_is_task_specific():
    from DAG.decompose import DecompNode as LeafNode

    creative = pipeline._leaf_system_prompt(
        LeafNode("n1", "write a story", "simple", 3, 1, task_type="creative_writing")
    )
    extraction = pipeline._leaf_system_prompt(
        LeafNode("n2", "extract items", "simple", 3, 1, task_type="extraction")
    )

    assert "creative writing task" in creative
    assert "300-400 words" in creative
    assert "never stop mid-sentence" in creative
    assert "extraction task" in extraction
    assert "concrete list" in extraction
    assert "creative writing task" not in extraction


def test_creative_and_code_leaves_finish_the_artifact(monkeypatch):
    from DAG.decompose import DecompNode as LeafNode

    monkeypatch.setenv("ROUGE_LEAF_TOKEN_CAPS", "1")
    creative = LeafNode("n1", "write a story", "simple", 3, 1, task_type="creative_writing")
    code = LeafNode("n2", "write code", "simple", 3, 1, task_type="code_generation")
    extraction = LeafNode("n3", "extract items", "simple", 3, 1, task_type="extraction")

    assert pipeline._leaf_max_tokens(creative) == 640
    assert pipeline._leaf_max_tokens(code) == 640
    assert pipeline._leaf_max_tokens(extraction) == 256


def test_ultra_short_prompt_skips_classifier(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "classify",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("ultra-short prompts must skip embedding")
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "decompose",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("ultra-short prompts must not decompose")
        ),
    )
    calls = []
    monkeypatch.setattr(
        pipeline,
        "generate_int4",
        lambda *args, **kwargs: (
            calls.append(kwargs),
            GenerationResult(response="You are welcome!"),
        )[1],
    )

    result = pipeline.run_pipeline("Thank you", pipeline_id="ty")

    assert result.final_answer == "You are welcome!"
    assert len(calls) == 1
    assert calls[0]["purpose"] == "trivial_direct"
    assert result.task_results[0].engine == "INT4"
    assert result.classification.notes == "classifier skipped: ultra-short prompt"
    assert any("skipped" in warning for warning in result.warnings)


def test_planner_repair_retry_succeeds(monkeypatch):
    calls = []

    def flaky_planner(node_text, node_id, request_id=None, **kwargs):
        calls.append(request_id or "")
        if ":repair:" in (request_id or ""):
            return {
                "status": 200,
                "model": "test",
                "clause_id": node_id,
                "dag": {
                    "nodes": [
                        {
                            "node_id": "n0",
                            "text": "Do the thing",
                            "intent_type": "simple",
                            "token_length": 3,
                            "atomic": True,
                        }
                    ],
                    "edges": [],
                },
            }
        return {"not": "a valid DAG response"}

    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(decompose_module, "call_int4_engine", flaky_planner)
    monkeypatch.setattr(
        decompose_module, "classify", lambda *args, **kwargs: classification("simple")
    )
    tracker = decompose_module.new_attempt_tracker()
    root = DagNode(
        node_id="root", text="complex task", intent_type="complex", token_length=4
    )

    result = decompose(
        root, 0, root.text, pipeline_id="repair", attempt_tracker=tracker
    )

    assert result.resolved_via == "decomposed"
    assert len(calls) == 2
    assert tracker["fail_streak"] == 0
    assert tracker["used"] == 2  # initial attempt + budgeted repair call


def test_planner_failure_falls_back_monolithically(monkeypatch):
    plan_calls = []

    def failing_planner(node_text, node_id, request_id=None, **kwargs):
        plan_calls.append(request_id or "")
        return {"not": "a valid DAG response"}

    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(decompose_module, "call_int4_engine", failing_planner)
    monkeypatch.setattr(
        decompose_module, "classify", lambda *args, **kwargs: classification("simple")
    )
    fallback_calls = []

    def fake_fallback(prompt, **kwargs):
        fallback_calls.append((prompt, kwargs))
        return GenerationResult(response="monolithic answer")

    monkeypatch.setattr(decompose_module, "generate_int8", fake_fallback)
    root = DagNode(
        node_id="root",
        text="Summarize this report; the appendix has the numbers.",
        intent_type="mixed_intent",
        token_length=9,
    )

    result = decompose(root, 0, root.text, pipeline_id="clausedag")

    assert result.resolved_via == "int8_fallback"
    assert result.response == "monolithic answer"
    assert "schema validation failed" in result.failure_reason
    assert len(fallback_calls) == 1
    assert fallback_calls[0][0] == root.text
    # one initial attempt + one repair attempt, then the monolithic fallback
    assert len(plan_calls) == 2


@pytest.mark.usefixtures("fix_concat_off")
def test_synthesis_rescue_concatenates_dropped_task(monkeypatch):
    """Both leaves answered, but the synthesis only reflects the second one:
    the first task must be rescued by concatenation (no list items involved)."""
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=4,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "museum task", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "quantum task", "simple", 2, 1, resolved_via="leaf"),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    leaf_texts = [
        "The museum displays ancient pottery and coins.",
        "Quantum computers use qubits for calculation.",
    ]

    def fake_generate(prompt, **kwargs):
        if kwargs["purpose"] == "synthesis":
            return GenerationResult(response="Quantum computers use qubits.")
        return GenerationResult(response=leaf_texts.pop(0))

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)
    monkeypatch.setattr(
        pipeline,
        "count_int8_tokens",
        lambda *args, **kwargs: TokenCountResult(100, 2048, 128, 1820, 512, True),
    )

    monkeypatch.setenv("ROUGE_SKIP_SYNTHESIS", "0")
    result = pipeline.run_pipeline("test prompt", pipeline_id="prosedrop")

    assert "pottery" in result.final_answer
    assert "qubits" in result.final_answer
    assert any("concatenated leaf" in warning for warning in result.warnings)


def test_telemetry_failure_returns_none_and_stays_optimistic(monkeypatch):
    def boom(*args, **kwargs):
        raise ConnectionError("api down")

    monkeypatch.setattr(decompose_module.requests, "get", boom)

    assert decompose_module.get_free_vram_mb() is None
    assert decompose_module.has_vram_headroom(350) is True


def test_exhausted_budget_skips_repair_call(monkeypatch):
    plan_calls = []

    def failing_planner(node_text, node_id, request_id=None, **kwargs):
        plan_calls.append(request_id or "")
        raise ValueError("bad plan")

    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(decompose_module, "call_int4_engine", failing_planner)
    monkeypatch.setattr(
        decompose_module,
        "generate_int8",
        lambda *args, **kwargs: GenerationResult(response="fallback answer"),
    )
    tracker = decompose_module.new_attempt_tracker(limit=1)
    root = DagNode(
        node_id="root", text="complex task", intent_type="complex", token_length=4
    )

    result = decompose(
        root, 0, root.text, pipeline_id="norepair", attempt_tracker=tracker
    )

    assert result.resolved_via == "int8_fallback"
    assert plan_calls == ["norepair:decompose:root"]
    assert "budget exhausted" in result.failure_reason


def test_extract_json_payload_handles_nested_objects():
    raw = (
        "Here is your plan:\n```json\n"
        '{"nodes": [{"node_id": "n0", "meta": {"priority": 1}}], "edges": []}\n'
        "```\nDone."
    )
    payload = decompose_module._extract_json_payload(raw)
    assert payload["nodes"][0]["meta"] == {"priority": 1}

    with pytest.raises(json.JSONDecodeError):
        decompose_module._extract_json_payload("no braces here")


def test_word_present_uses_boundaries():
    assert pipeline._word_present("forests vary", "forest") is True
    assert pipeline._word_present("concatenate the files", "cat") is False
    assert pipeline._word_present("classes resume monday", "class") is True


@pytest.mark.usefixtures("fix_concat_off")
def test_synthesis_rescue_on_condensed_final(monkeypatch):
    """Synthesis keeps a trace of every task yet compresses two substantial
    leaves into one thin sentence: length rescue must concatenate."""
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=4,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "orchard task", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "market task", "simple", 2, 1, resolved_via="leaf"),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    leaf_texts = [
        "The red apples grow in the orchard every spring season.",
        "Apples are harvested in autumn and sold at markets.",
    ]

    def fake_generate(prompt, **kwargs):
        if kwargs["purpose"] == "synthesis":
            return GenerationResult(response="Apples: spring growth, autumn markets.")
        return GenerationResult(response=leaf_texts.pop(0))

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)
    monkeypatch.setattr(
        pipeline,
        "count_int8_tokens",
        lambda *args, **kwargs: TokenCountResult(100, 2048, 128, 1820, 512, True),
    )

    monkeypatch.setenv("ROUGE_SKIP_SYNTHESIS", "0")
    result = pipeline.run_pipeline("test prompt", pipeline_id="condensed")

    assert "orchard" in result.final_answer
    assert "markets" in result.final_answer
    assert any("concatenated leaf" in warning for warning in result.warnings)


def _two_leaf_tree(first_task_type="unknown", second_task_type="unknown"):
    return DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=4,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "first task", "simple", 2, 1,
                       resolved_via="leaf", task_type=first_task_type),
            DecompNode("root_n2", "second task", "simple", 2, 1,
                       resolved_via="leaf", task_type=second_task_type),
        ],
    )


def test_skip_synthesis_joins_independent_leaves(monkeypatch):
    monkeypatch.delenv("ROUGE_SKIP_SYNTHESIS", raising=False)
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    monkeypatch.setattr(
        pipeline, "decompose", lambda *args, **kwargs: _two_leaf_tree()
    )
    calls = []

    def fake_generate(prompt, **kwargs):
        calls.append(kwargs["purpose"])
        if kwargs["purpose"] == "synthesis":
            raise AssertionError("independent leaves must skip synthesis")
        return GenerationResult(response=f"answer for {prompt[:20]}")

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)
    monkeypatch.setattr(
        pipeline,
        "count_int8_tokens",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("joined path needs no token counting")
        ),
    )

    result = pipeline.run_pipeline("test prompt", pipeline_id="skipjoin")

    assert calls == ["leaf", "leaf"]
    assert result.synthesis_rounds == 0
    assert result.final_generation is None
    assert "### first task" in result.final_answer
    assert "### second task" in result.final_answer
    assert any("joined without synthesis" in warning for warning in result.warnings)


@pytest.mark.usefixtures("fix_concat_off")
def test_skip_synthesis_off_still_synthesizes(monkeypatch):
    monkeypatch.setenv("ROUGE_SKIP_SYNTHESIS", "0")
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    monkeypatch.setattr(
        pipeline, "decompose", lambda *args, **kwargs: _two_leaf_tree()
    )

    def fake_generate(prompt, **kwargs):
        if kwargs["purpose"] == "synthesis":
            return GenerationResult(response="synthesized")
        return GenerationResult(response="leaf answer")

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)
    monkeypatch.setattr(
        pipeline,
        "count_int8_tokens",
        lambda *args, **kwargs: TokenCountResult(100, 2048, 128, 1820, 512, True),
    )

    result = pipeline.run_pipeline("test prompt", pipeline_id="skipoff")

    assert result.final_answer == "synthesized"
    assert result.final_generation is not None


def test_leaf_token_caps_by_task_type(monkeypatch):
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    monkeypatch.setattr(
        pipeline, "decompose",
        lambda *args, **kwargs: _two_leaf_tree("extraction", "code_generation"),
    )
    seen = {}

    def fake_generate(prompt, **kwargs):
        seen[prompt] = kwargs["max_tokens"]
        return GenerationResult(response="ok")

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)

    pipeline.run_pipeline("test prompt", pipeline_id="caps")

    ext_prompt = next(p for p in seen if "extract" in p or "first task" in p)
    code_prompt = next(p for p in seen if p != ext_prompt)
    assert seen[ext_prompt] == 256
    assert seen[code_prompt] == 640


def test_leaf_token_caps_off_uses_full_budget(monkeypatch):
    monkeypatch.setenv("ROUGE_LEAF_TOKEN_CAPS", "0")
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    monkeypatch.setattr(
        pipeline, "decompose",
        lambda *args, **kwargs: _two_leaf_tree("extraction", "summarization"),
    )
    seen = []

    def fake_generate(prompt, **kwargs):
        seen.append(kwargs["max_tokens"])
        return GenerationResult(response="ok")

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)

    pipeline.run_pipeline("test prompt", pipeline_id="capsoff")

    assert seen and all(budget == 384 for budget in seen)


@pytest.mark.usefixtures("fix_concat_off")
def test_dependency_context_follows_tree_order(monkeypatch):
    """Slow first leaf must not reorder dependency context for its dependent."""
    monkeypatch.setenv("ROUGE_SYNTHESIS_POLICY", "always")
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=6,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "first task", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "second task", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n3", "third task", "simple", 2, 1,
                       resolved_via="leaf", dependencies=["root_n1", "root_n2"]),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    prompts = {}

    def fake_generate(prompt, **kwargs):
        if '"first task"' in prompt or "'first task'" in prompt or "first task" in prompt:
            import time as time_module

            time_module.sleep(0.3)
        prompts[kwargs.get("request_id", "")] = prompt
        if kwargs["purpose"] == "synthesis":
            return GenerationResult(response="done with both tasks completed successfully")
        return GenerationResult(response="leaf done")

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)
    monkeypatch.setattr(
        pipeline,
        "count_int8_tokens",
        lambda *args, **kwargs: TokenCountResult(100, 2048, 128, 1820, 512, True),
    )

    result = pipeline.run_pipeline("test prompt", pipeline_id="deporder")

    assert result.final_answer == "done with both tasks completed successfully"
    third_prompt = prompts["deporder:leaf:root_n3"]
    assert third_prompt.index("first task") < third_prompt.index("second task")


def test_leaf_prompt_shares_prefix_across_leaves():
    from DAG.decompose import DecompNode as LeafNode

    first = pipeline._leaf_prompt(
        LeafNode("n1", "first task", "simple", 2, 1, resolved_via="leaf"),
        [],
    )
    second = pipeline._leaf_prompt(
        LeafNode("n2", "second task", "simple", 2, 1, resolved_via="leaf"),
        [],
    )
    # The shared header stays first in the rendered prompt (llama.cpp reuses
    # that KV prefix); the payload itself no longer repeats the full original
    # request.
    assert first.startswith("Current task:\nfirst task")
    assert second.startswith("Current task:\nsecond task")
    for prompt in (first, second):
        assert "original_prompt" not in prompt
        assert prompt.index("Results from earlier steps") > prompt.index("Current task")


@pytest.mark.usefixtures("fix_concat_off")
def test_chunk_reduce_splits_oversized_task(monkeypatch):
    monkeypatch.setenv("ROUGE_SYNTHESIS_POLICY", "always")
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=6,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "big task", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "small task", "simple", 2, 1,
                       resolved_via="leaf", dependencies=["root_n1"]),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    long_text = "word " * 400
    synth_text = "done " * 500

    def fake_generate(prompt, **kwargs):
        if kwargs["purpose"] == "leaf":
            return GenerationResult(response=long_text)
        if kwargs["purpose"] == "reduction":
            return GenerationResult(response="ok", generated_tokens=5)
        return GenerationResult(response=synth_text)

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)

    def fake_count(prompt, **kwargs):
        units = len(prompt) // 4
        fits = len(prompt) < 600
        return TokenCountResult(
            input_tokens=units,
            context_size=2048,
            safety_margin_tokens=128,
            available_output_tokens=1400 if fits else 20,
            reserved_output_tokens=kwargs["reserved_output_tokens"],
            fits=fits,
        )

    monkeypatch.setattr(pipeline, "count_int8_tokens", fake_count)
    reductions = []
    original_generate = fake_generate

    def counting_generate(prompt, **kwargs):
        if kwargs["purpose"] == "reduction":
            reductions.append(prompt)
        return original_generate(prompt, **kwargs)

    monkeypatch.setattr(pipeline, "generate_int8", counting_generate)
    monkeypatch.setattr(pipeline, "generate_int4", counting_generate)

    result = pipeline.run_pipeline("test prompt", pipeline_id="chunked")

    assert result.final_answer == synth_text
    assert len(reductions) >= 2


def test_chunk_reduce_off_raises_on_oversized_task(monkeypatch):
    monkeypatch.setenv("ROUGE_CHUNK_REDUCE", "0")
    task = pipeline.TaskResult("n1", "big task", "word " * 400, "leaf")
    monkeypatch.setattr(
        pipeline,
        "count_int8_tokens",
        lambda *args, **kwargs: TokenCountResult(1900, 2048, 128, 20, 256, False),
    )

    with pytest.raises(pipeline.PipelineExecutionError, match="cannot fit"):
        pipeline._build_reduction_batches([task])


def test_two_clause_then_plan_is_sequential():
    plan = decompose_module.deterministic_two_clause_plan(
        "Summarize the incident report, then write a Python check."
    )

    assert plan == ("Summarize the incident report", "write a Python check.", True)


def test_two_clause_also_plan_is_independent():
    plan = decompose_module.deterministic_two_clause_plan(
        "Summarize the incident report and also write a Python check."
    )

    assert plan == ("Summarize the incident report", "write a Python check.", False)


def test_ambiguous_prompts_keep_the_planner():
    # The first clause is a statement, not an imperative task, so the split is
    # not clean enough to build a DAG without the planner.
    assert decompose_module.deterministic_two_clause_plan(
        "The report is long, so write a Python check."
    ) is None
    # More clauses than the deterministic leaf budget still needs the planner.
    assert decompose_module.deterministic_clause_plan(
        "Extract the actions, then rank them, then explain the ranking, "
        "then summarize it, then write a check."
    ) is None


def test_three_clause_plan_links_backreferences():
    plan = decompose_module.deterministic_clause_plan(
        "Extract all email addresses from the logs, write a script that "
        "validates them, and summarize what you found."
    )

    assert plan == [
        ("Extract all email addresses from the logs", []),
        ("write a script that validates them", [0]),
        ("summarize what you found.", [0, 1]),
    ]


def test_two_clause_dag_skips_the_int4_parser(monkeypatch):
    calls = []

    def fail_planner(*args, **kwargs):
        calls.append(args)
        raise AssertionError("a deterministic two-clause DAG must not call the planner")

    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(decompose_module, "call_int4_engine", fail_planner)
    monkeypatch.setattr(
        decompose_module, "classify", lambda *args, **kwargs: classification("simple")
    )
    root = DagNode(
        node_id="root",
        text="Summarize the incident report, then write a Python check.",
        intent_type="mixed_intent",
        token_length=12,
    )

    result = decompose(root, 0, root.text, pipeline_id="det")

    assert not calls
    assert result.resolved_via == "decomposed"
    assert [child.text for child in result.children] == [
        "Summarize the incident report",
        "write a Python check.",
    ]
    first, second = result.children
    assert all(child.resolved_via == "leaf" for child in result.children)
    assert second.dependencies == [first.node_id]
    assert first.dependencies == []


def test_deterministic_dag_reuses_segmented_task_types(monkeypatch):
    calls = []

    def fail_classify(*args, **kwargs):
        calls.append(args)
        raise AssertionError(
            "deterministic DAG must reuse segmentation task types, not re-classify"
        )

    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(
        decompose_module,
        "call_int4_engine",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("planner must not run for a deterministic split")
        ),
    )
    monkeypatch.setattr(decompose_module, "classify", fail_classify)
    root = DagNode(
        node_id="root",
        text="Summarize the incident report, then write a Python check.",
        intent_type="mixed_intent",
        token_length=12,
    )

    result = decompose(
        root,
        0,
        root.text,
        pipeline_id="det-tasktypes",
        task_type="mixed",
        clause_task_types=["summarization", "code_generation"],
    )

    assert not calls
    assert result.resolved_via == "decomposed"
    assert [child.text for child in result.children] == [
        "Summarize the incident report",
        "write a Python check.",
    ]
    first, second = result.children
    assert first.task_type == "summarization"
    assert second.task_type == "code_generation"
    assert second.dependencies == [first.node_id]
    assert first.resolved_via == "leaf"
    assert second.resolved_via == "leaf"


def test_parallel_two_clause_dag_has_no_dependencies(monkeypatch):
    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(
        decompose_module,
        "call_int4_engine",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("planner must not run")
        ),
    )
    monkeypatch.setattr(
        decompose_module, "classify", lambda *args, **kwargs: classification("simple")
    )
    root = DagNode(
        node_id="root",
        text="Summarize the incident report and also write a Python check.",
        intent_type="mixed_intent",
        token_length=12,
    )

    result = decompose(root, 0, root.text, pipeline_id="detpar")

    assert all(not child.dependencies for child in result.children)


def test_three_clause_dag_skips_the_int4_parser(monkeypatch):
    calls = []

    def fail_planner(*args, **kwargs):
        calls.append(args)
        raise AssertionError("a clean three-clause split must not call the planner")

    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(decompose_module, "call_int4_engine", fail_planner)
    root = DagNode(
        node_id="root",
        text=(
            "Extract all email addresses from the logs, write a script that "
            "validates them, and summarize what you found."
        ),
        intent_type="mixed_intent",
        token_length=24,
    )

    result = decompose(
        root,
        0,
        root.text,
        pipeline_id="det3",
        task_type="mixed",
        clause_task_types=["extraction", "code_generation", "summarization"],
    )

    assert not calls
    assert result.resolved_via == "decomposed"
    assert [child.text for child in result.children] == [
        "Extract all email addresses from the logs",
        "write a script that validates them",
        "summarize what you found.",
    ]
    first, second, third = result.children
    assert [child.task_type for child in result.children] == [
        "extraction",
        "code_generation",
        "summarization",
    ]
    assert first.dependencies == []
    assert second.dependencies == [first.node_id]
    assert third.dependencies == [first.node_id, second.node_id]
    assert all(child.resolved_via == "leaf" for child in result.children)


def test_planner_directive_is_terse():
    prompt = decompose_module.INT4_DAG_SYSTEM_PROMPT

    assert len(prompt) < 900
    assert "few-shot" not in prompt.lower()
    assert decompose_module.DAG_PARSE_MAX_TOKENS <= 256


def test_dag_grammar_compiles(llama_cpp_module):
    grammar = llama_cpp_module.LlamaGrammar.from_string(
        decompose_module.DAG_JSON_GRAMMAR, verbose=False
    )

    assert grammar is not None


def test_short_prompt_below_parse_breakeven_answers_monolithically(monkeypatch):
    monkeypatch.setenv("ROUGE_BREAKEVEN", "1")
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    monkeypatch.setattr(
        pipeline,
        "decompose",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("a below-break-even prompt must not be parsed")
        ),
    )
    calls = []

    def fake_generate(prompt, **kwargs):
        calls.append(kwargs)
        return GenerationResult(response="direct answer")

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)

    result = pipeline.run_pipeline(
        "Summarize the incident report and also check the endpoint.",
        pipeline_id="breakeven",
    )

    assert len(calls) == 1
    assert calls[0]["purpose"] == "breakeven_direct"
    assert calls[0]["max_tokens"] == pipeline.BREAKEVEN_MAX_TOKENS
    assert result.task_results[0].resolved_via == "breakeven_direct"
    assert result.final_answer == "direct answer"


def test_prompt_above_parse_breakeven_still_decomposes(monkeypatch):
    monkeypatch.setenv("ROUGE_BREAKEVEN", "1")
    large = classification("mixed_intent")
    large.clauses[0].token_count = pipeline.PARSE_OVERHEAD_TOKENS + 10
    monkeypatch.setattr(pipeline, "classify", lambda *args, **kwargs: large)
    calls = []

    def fake_decompose(*args, **kwargs):
        calls.append(kwargs)
        return DecompNode("root", "test prompt", "mixed_intent", 3, 0, resolved_via="leaf")

    monkeypatch.setattr(pipeline, "decompose", fake_decompose)
    monkeypatch.setattr(
        pipeline, "generate_int8", lambda prompt, **kwargs: GenerationResult(response="ok")
    )

    result = pipeline.run_pipeline(
        "Summarize the incident report and also check the endpoint.",
        pipeline_id="breakeven-off",
    )

    assert calls
    assert result.final_answer == "ok"


def test_fallback_and_leaf_results_are_both_kept(monkeypatch):
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=3,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode(
                "root_n1", "summarize", "simple", 2, 1,
                resolved_via="leaf", task_type="summarization",
            ),
            DecompNode(
                "root_n2", "write code", "complex", 2, 1,
                resolved_via="int8_fallback", response="fallback answer",
            ),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)

    def fake_generate(prompt, **kwargs):
        return GenerationResult(response="leaf answer")

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)
    monkeypatch.setattr(
        pipeline,
        "count_int8_tokens",
        lambda *args, **kwargs: TokenCountResult(100, 2048, 128, 1820, 1024, True),
    )

    result = pipeline.run_pipeline("test prompt", pipeline_id="mixedfallback")

    assert [task.resolved_via for task in result.task_results] == [
        "leaf",
        "int8_fallback",
    ]
    assert result.task_results[0].response == "leaf answer"
    assert result.task_results[1].response == "fallback answer"


def test_deterministic_dag_switch_off_uses_parser(monkeypatch):
    monkeypatch.setenv("ROUGE_DETERMINISTIC_DAG", "0")
    calls = []

    def fake_planner(*args, **kwargs):
        calls.append(args)
        return {
            "status": 200,
            "model": "test",
            "clause_id": "root",
            "dag": {
                "nodes": [
                    {
                        "node_id": "a",
                        "text": "Summarize the incident report",
                        "intent_type": "simple",
                        "token_length": 5,
                        "atomic": True,
                    },
                    {
                        "node_id": "b",
                        "text": "write a Python check",
                        "intent_type": "simple",
                        "token_length": 5,
                        "atomic": True,
                    },
                ],
                "edges": [{"from": "a", "to": "b"}],
            },
        }

    monkeypatch.setattr(decompose_module, "has_vram_headroom", lambda *args: True)
    monkeypatch.setattr(decompose_module, "call_int4_engine", fake_planner)
    monkeypatch.setattr(
        decompose_module, "classify", lambda *args, **kwargs: classification("simple")
    )
    root = DagNode(
        node_id="root",
        text="Summarize the incident report, then write a Python check.",
        intent_type="mixed_intent",
        token_length=12,
    )

    result = decompose(root, 0, root.text, pipeline_id="detoff")

    assert calls
    assert len(result.children) == 2


def test_sentence_start_then_plan_is_sequential():
    plan = decompose_module.deterministic_two_clause_plan(
        "Extract the action items. Then provide a brief recap of the meeting."
    )

    assert plan == ("Extract the action items", "provide a brief recap of the meeting.", True)


def test_leaf_payload_slice_off_keeps_full_payload(monkeypatch):
    monkeypatch.delenv("ROUGE_LEAF_SLICE_LINES", raising=False)
    payload = "\n".join(f"line {i}" for i in range(110))
    code_node = DecompNode(
        node_id="n0",
        text="write a script that parses log lines",
        intent_type="complex",
        token_length=10,
        depth=1,
        atomic=True,
        task_type="code_generation",
        payload=payload,
    )
    prompt = pipeline._leaf_prompt(code_node, [])
    assert "line 109" in prompt
    assert "Payload summary:" not in prompt


def test_leaf_payload_slice_on_slices_code_and_schema_keeps_sum_ext(monkeypatch):
    monkeypatch.setenv("ROUGE_LEAF_SLICE_LINES", "15")
    payload = "\n".join(f"line {i}" for i in range(110))

    code_node = DecompNode(
        node_id="n0",
        text="write a script that parses log lines",
        intent_type="complex",
        token_length=10,
        depth=1,
        atomic=True,
        task_type="code_generation",
        payload=payload,
    )
    schema_node = DecompNode(
        node_id="n1",
        text="define a JSON schema for these log lines",
        intent_type="complex",
        token_length=10,
        depth=1,
        atomic=True,
        task_type="unknown",
        payload=payload,
    )
    sum_node = DecompNode(
        node_id="n2",
        text="summarize the log lines",
        intent_type="simple",
        token_length=10,
        depth=1,
        atomic=True,
        task_type="summarization",
        payload=payload,
    )
    ext_node = DecompNode(
        node_id="n3",
        text="extract error codes from the log lines",
        intent_type="simple",
        token_length=10,
        depth=1,
        atomic=True,
        task_type="extraction",
        payload=payload,
    )

    code_prompt = pipeline._leaf_prompt(code_node, [])
    schema_prompt = pipeline._leaf_prompt(schema_node, [])
    sum_prompt = pipeline._leaf_prompt(sum_node, [])
    ext_prompt = pipeline._leaf_prompt(ext_node, [])

    assert "Payload summary: 110 lines total; showing first 15 sample lines." in code_prompt
    assert "line 14" in code_prompt
    assert "line 15" not in code_prompt
    assert "Payload summary: 110 lines total; showing first 15 sample lines." in schema_prompt
    assert "line 109" in sum_prompt
    assert "line 109" in ext_prompt


def test_leaf_payload_slice_chunks_oversized_leaf_without_413(monkeypatch):
    monkeypatch.setenv("ROUGE_LEAF_SLICE_LINES", "15")
    monkeypatch.setenv("ROUGE_BREAKEVEN", "0")
    monkeypatch.setenv("ROUGE_SKIP_SYNTHESIS", "1")
    monkeypatch.delenv("ROUGE_FIX_LEAF_FACTS", raising=False)
    payload = "\n".join(f"2026-12-09T10:00:{i%60:02d}Z ERROR gateway E1001 fail" for i in range(60))

    monkeypatch.setattr(
        pipeline,
        "classify",
        lambda *a, **kw: classification("simple"),
    )
    monkeypatch.setattr(
        pipeline,
        "decompose",
        lambda root, *a, **kw: DecompNode(
            node_id="root",
            text="summarize the log",
            intent_type="simple",
            token_length=root.token_length,
            depth=0,
            atomic=True,
            resolved_via="leaf",
            task_type="summarization",
            payload=payload,
        ),
    )

    def fake_count(prompt, **kwargs):
        lines = len(prompt.splitlines())
        return TokenCountResult(
            input_tokens=lines * 100,
            context_size=8192,
            safety_margin_tokens=128,
            available_output_tokens=1024,
            reserved_output_tokens=256,
            fits=lines <= 40,
        )

    calls = []

    def fake_gen(prompt, **kwargs):
        calls.append(kwargs.get("request_id"))
        assert len(prompt.splitlines()) <= 40
        return GenerationResult(
            response="chunk ok",
            input_tokens=100,
            generated_tokens=10,
            max_tokens_used=256,
            context_size=8192,
        )

    monkeypatch.setattr(pipeline, "count_int8_tokens", fake_count)
    monkeypatch.setattr(pipeline, "generate_int4", fake_gen)
    monkeypatch.setattr(pipeline, "generate_int8", fake_gen)

    res = pipeline.run_pipeline(f"summarize the log\n\n{payload}")
    assert res.final_answer == "chunk ok"
    assert any(":c0" in str(c) for c in calls)
    assert any(":reduce" in str(c) for c in calls)


def test_fix_concat_off_keeps_original_prompt_in_synthesis(monkeypatch):
    monkeypatch.delenv("ROUGE_FIX_CONCAT", raising=False)
    tasks = [
        pipeline.TaskResult(
            node_id="a",
            instruction="summarize the log",
            response="Two errors occurred.",
            resolved_via="leaf",
        )
    ]
    prompt = pipeline._synthesis_prompt("FULL ORIGINAL PAYLOAD " * 50, tasks)
    assert "original_prompt" in prompt
    assert "FULL ORIGINAL PAYLOAD" in prompt


def test_fix_concat_on_skips_additive_and_synthesizes_dependent(monkeypatch):
    monkeypatch.setenv("ROUGE_FIX_CONCAT", "1")
    monkeypatch.setenv("ROUGE_SYNTHESIS_POLICY", "always")

    additive_node = DecompNode(
        node_id="b",
        text="write a Python function",
        intent_type="complex",
        token_length=5,
        depth=1,
        atomic=True,
    )
    dependent_node = DecompNode(
        node_id="b",
        text="rewrite the summary as a short poem",
        intent_type="complex",
        token_length=7,
        depth=1,
        atomic=True,
        dependencies=["a"],
    )
    assert pipeline._node_needs_synthesis(additive_node) is False
    assert pipeline._node_needs_synthesis(dependent_node) is True

    tasks = [
        pipeline.TaskResult(
            node_id="a",
            instruction="summarize",
            response="Gateway timed out twice and recovered after pool reset.",
            resolved_via="leaf",
            generated_tokens=10,
        )
    ]
    synth_prompt = pipeline._synthesis_prompt("HUGE PAYLOAD " * 500, tasks)
    assert "original_prompt" not in synth_prompt
    assert "HUGE PAYLOAD" not in synth_prompt
    assert len(synth_prompt.split()) < 2 * 25


def test_fix_concat_on_skips_predictable_rescue(monkeypatch):
    monkeypatch.setenv("ROUGE_FIX_CONCAT", "1")
    monkeypatch.setenv("ROUGE_BREAKEVEN", "0")

    monkeypatch.setattr(pipeline, "classify", lambda *a, **kw: classification("mixed_intent"))
    leaf_a = DecompNode(
        node_id="a",
        text="list the errors",
        intent_type="simple",
        token_length=4,
        depth=1,
        atomic=True,
        resolved_via="leaf",
        task_type="extraction",
    )
    leaf_b = DecompNode(
        node_id="b",
        text="rewrite it briefly",
        intent_type="complex",
        token_length=4,
        depth=1,
        atomic=True,
        resolved_via="leaf",
        dependencies=["a"],
        task_type="creative_writing",
    )
    monkeypatch.setattr(
        pipeline,
        "decompose",
        lambda root, *a, **kw: DecompNode(
            node_id="root",
            text=root.text,
            intent_type="mixed",
            token_length=root.token_length,
            depth=0,
            resolved_via="decomposed",
            children=[leaf_a, leaf_b],
        ),
    )

    synth_called = []
    monkeypatch.setattr(pipeline, "_synthesize", lambda *a, **kw: synth_called.append(True))

    def fake_gen(prompt, **kwargs):
        return GenerationResult(
            response="- item 1\n- item 2\n- item 3\n- item 4",
            input_tokens=20,
            generated_tokens=16,
            max_tokens_used=256,
            context_size=8192,
        )

    monkeypatch.setattr(pipeline, "generate_int4", fake_gen)
    monkeypatch.setattr(pipeline, "generate_int8", fake_gen)

    res = pipeline.run_pipeline("list the errors and rewrite it briefly")
    assert not synth_called
    assert any("predictable rescue" in w for w in res.warnings)


def test_fix_concat_dependent_ref_directions(monkeypatch):
    monkeypatch.setenv("ROUGE_FIX_CONCAT", "1")

    def _node(text: str) -> DecompNode:
        return DecompNode(
            node_id="b",
            text=text,
            intent_type="complex",
            token_length=8,
            depth=1,
            atomic=True,
            dependencies=["a"],
        )

    # Relative pronoun "that" must NOT trigger synthesis
    assert pipeline._node_needs_synthesis(_node("create a regex that recognizes those codes")) is False

    # Real transformations / anaphoric references MUST trigger synthesis
    assert pipeline._node_needs_synthesis(_node("combine both lists into one JSON object")) is True
    assert pipeline._node_needs_synthesis(_node("rewrite the summary as a poem")) is True
    assert pipeline._node_needs_synthesis(_node("based on that, draft an action plan")) is True
    assert pipeline._node_needs_synthesis(_node("merge the results")) is True


def test_multiple_leaves_joined_in_order_when_fix_concat_on(monkeypatch):
    monkeypatch.setenv("ROUGE_FIX_CONCAT", "1")
    monkeypatch.setenv("ROUGE_SKIP_SYNTHESIS", "0")
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=3,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "first task", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "second task", "simple", 2, 1, resolved_via="leaf"),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    calls = []
    leaf_texts = [
        "The forest holds tall oak trees.",
        "Rivers run to the open ocean.",
    ]

    def fake_gen(prompt, **kwargs):
        calls.append(kwargs["purpose"])
        if kwargs["purpose"] == "synthesis":
            raise AssertionError("synthesis must not run when ROUGE_FIX_CONCAT=1")
        return GenerationResult(response=leaf_texts.pop(0))

    monkeypatch.setattr(pipeline, "generate_int8", fake_gen)
    monkeypatch.setattr(pipeline, "generate_int4", fake_gen)

    result = pipeline.run_pipeline("test prompt", pipeline_id="concat_order")

    assert calls == ["leaf", "leaf"]
    assert result.final_generation is None
    assert result.final_answer == (
        "### first task\nThe forest holds tall oak trees.\n\n"
        "### second task\nRivers run to the open ocean."
    )


def test_simple_leaf_int4_and_complex_leaf_int8_when_fix_concat_on(monkeypatch):
    monkeypatch.setenv("ROUGE_FIX_CONCAT", "1")
    monkeypatch.setenv("ROUGE_SKIP_SYNTHESIS", "0")
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=4,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "simple task", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "complex task", "complex", 2, 1, resolved_via="leaf"),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    engines = []

    monkeypatch.setattr(
        pipeline,
        "generate_int4",
        lambda *a, **kw: (engines.append("INT4"), GenerationResult(response="simple answer"))[1],
    )
    monkeypatch.setattr(
        pipeline,
        "generate_int8",
        lambda *a, **kw: (engines.append("INT8"), GenerationResult(response="complex answer"))[1],
    )

    result = pipeline.run_pipeline("test prompt", pipeline_id="engines_concat")

    assert engines == ["INT4", "INT8"]
    assert [task.engine for task in result.task_results] == ["INT4", "INT8"]
    assert result.final_generation is None
    assert "### simple task\nsimple answer" in result.final_answer
    assert "### complex task\ncomplex answer" in result.final_answer


def test_independent_leaves_concurrent_when_fix_concat_on(monkeypatch):
    monkeypatch.setenv("ROUGE_FIX_CONCAT", "1")
    monkeypatch.setenv("ROUGE_SKIP_SYNTHESIS", "0")
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=4,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "first task", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "second task", "simple", 2, 1, resolved_via="leaf"),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    barrier = threading.Barrier(2, timeout=10)

    def fake_parallel(prompt, **kwargs):
        barrier.wait()
        return GenerationResult(response="parallel answer")

    monkeypatch.setattr(pipeline, "generate_int4", fake_parallel)
    monkeypatch.setattr(
        pipeline,
        "generate_int8",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no synthesis call expected")),
    )

    result = pipeline.run_pipeline("test prompt", pipeline_id="parallel_concat")

    assert [task.engine for task in result.task_results] == ["INT4", "INT4"]
    assert result.final_answer == (
        "### first task\nparallel answer\n\n### second task\nparallel answer"
    )


def test_dependency_output_and_tree_order_when_fix_concat_on(monkeypatch):
    monkeypatch.setenv("ROUGE_FIX_CONCAT", "1")
    monkeypatch.setenv("ROUGE_SYNTHESIS_POLICY", "always")
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=6,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "first task", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "second task", "simple", 2, 1, resolved_via="leaf"),
            DecompNode(
                "root_n3",
                "third task",
                "simple",
                2,
                1,
                resolved_via="leaf",
                dependencies=["root_n1", "root_n2"],
            ),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    prompts = {}

    def fake_generate(prompt, **kwargs):
        if kwargs["purpose"] == "synthesis":
            raise AssertionError("synthesis must not run for non-transformative chain")
        if "first task" in prompt:
            import time as time_module

            time_module.sleep(0.1)
        prompts[kwargs.get("request_id", "")] = prompt
        return GenerationResult(response="leaf done")

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)

    result = pipeline.run_pipeline("test prompt", pipeline_id="deporder_concat")

    third_prompt = prompts["deporder_concat:leaf:root_n3"]
    assert third_prompt.index("first task") < third_prompt.index("second task")
    assert "### first task\nleaf done" in result.final_answer
    assert "### third task\nleaf done" in result.final_answer


def test_oversized_and_list_leaves_skip_synthesis_when_fix_concat_on(monkeypatch):
    monkeypatch.setenv("ROUGE_FIX_CONCAT", "1")
    monkeypatch.setenv("ROUGE_SYNTHESIS_POLICY", "always")
    monkeypatch.setattr(
        pipeline, "classify", lambda *args, **kwargs: classification("mixed_intent")
    )
    tree = DecompNode(
        node_id="root",
        text="test prompt",
        intent_type="mixed_intent",
        token_length=4,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode("root_n1", "list cars", "simple", 2, 1, resolved_via="leaf"),
            DecompNode("root_n2", "summarize engines", "simple", 2, 1, resolved_via="leaf"),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *args, **kwargs: tree)
    leaves = iter(["1. Toyota Corolla\n2. Honda Civic", "Engines vary by model."])

    def fake_generate(prompt, **kwargs):
        assert kwargs["purpose"] == "leaf"
        return GenerationResult(response=next(leaves))

    monkeypatch.setattr(pipeline, "generate_int8", fake_generate)
    monkeypatch.setattr(pipeline, "generate_int4", fake_generate)

    result = pipeline.run_pipeline("test prompt", pipeline_id="list_concat")

    assert result.final_generation is None
    assert "Toyota Corolla" in result.final_answer
    assert "Honda Civic" in result.final_answer
    assert "Engines vary by model." in result.final_answer


def test_root_node_no_duplicate_payload_110L_and_150L_no_413(monkeypatch):
    from gen_test_prompts import mixed_prompt

    monkeypatch.setenv("ROUGE_FIX_SEGMENTATION", "1")
    monkeypatch.setenv("ROUGE_FIX_VRAM_COST", "1")
    monkeypatch.setenv("ROUGE_FIX_CONCAT", "1")
    monkeypatch.setenv("ROUGE_LEAF_SLICE_LINES", "15")
    monkeypatch.delenv("ROUGE_FIX_LEAF_FACTS", raising=False)

    p110 = mixed_prompt(110)
    p150 = mixed_prompt(150)

    def _run_with_real_classify_mocked_llm(prompt: str, *, allow_decompose: bool):
        from classifier import aggregate as agg_mod

        fake_bank = {
            "extraction": [("count the status codes", [1.0, 0.0]), ("list the error messages", [1.0, 0.0])],
            "summarization": [("summarize the incident", [0.0, 1.0])],
        }
        monkeypatch.setattr(agg_mod, "_load_bank", lambda: fake_bank)
        monkeypatch.setattr(agg_mod, "get_backend", lambda: "minilm")
        monkeypatch.setattr(
            agg_mod,
            "embed_many",
            lambda texts: [
                [0.0, 1.0] if "summarize" in t.lower() else [1.0, 0.0]
                for t in texts
            ],
        )
        monkeypatch.setattr(
            decompose_module, "has_vram_headroom", lambda *a, **kw: allow_decompose
        )

        captured_root = {}
        orig_decompose = pipeline.decompose

        def tap_decompose(root, *a, **kw):
            captured_root["text"] = root.text
            captured_root["payload"] = root.payload
            return orig_decompose(root, *a, **kw)

        monkeypatch.setattr(pipeline, "decompose", tap_decompose)

        calls = []

        def fake_count(text, system_prompt="", reserved_output_tokens=256, safety_margin_tokens=128):
            in_tok = max(1, (len(system_prompt) + len(text)) // 4)
            avail = max(0, 8192 - in_tok - safety_margin_tokens)
            return TokenCountResult(
                input_tokens=in_tok,
                context_size=8192,
                safety_margin_tokens=safety_margin_tokens,
                available_output_tokens=avail,
                reserved_output_tokens=reserved_output_tokens,
                fits=avail >= reserved_output_tokens,
            )

        def fake_gen(text, **kwargs):
            sys_p = kwargs.get("system_prompt", "")
            in_tok = max(1, (len(sys_p) + len(text)) // 4)
            max_tok = int(kwargs.get("max_tokens", 256))
            if in_tok + 128 + max_tok > 8192:
                raise RuntimeError(f"413 Client Error: input={in_tok} exceeds 8192")
            copies_in_prompt = text.count("user=1000 ")
            calls.append(
                {
                    "prompt": text,
                    "input_tokens": in_tok,
                    "log_copies": copies_in_prompt,
                    "has_payload": "2024-06-15T" in text,
                }
            )
            return GenerationResult(
                response="ok",
                input_tokens=in_tok,
                generated_tokens=8,
                max_tokens_used=max_tok,
                context_size=8192,
            )

        monkeypatch.setattr(pipeline, "count_int8_tokens", fake_count)
        monkeypatch.setattr(pipeline, "generate_int8", fake_gen)
        monkeypatch.setattr(pipeline, "generate_int4", fake_gen)

        res = pipeline.run_pipeline(prompt, pipeline_id="nodup")
        return res, captured_root, calls

    # 1. mixed_prompt(110) single-leaf path: root.text has no log, 1 copy sent
    res_110_1, root_110_1, calls_110_1 = _run_with_real_classify_mocked_llm(
        p110, allow_decompose=False
    )
    assert "2024-06-15T" not in root_110_1["text"]
    assert "2024-06-15T13:00:00Z" in root_110_1["payload"]
    assert len(calls_110_1) == 1
    assert calls_110_1[0]["log_copies"] == 1
    expected_110_single = len(p110) // 4 + 90  # instruction + payload + leaf sys prompt
    actual_110_single = sum(c["input_tokens"] for c in calls_110_1)
    assert abs(actual_110_single - expected_110_single) / expected_110_single <= 0.05

    # 2. mixed_prompt(110) 3-leaf path: 3 leaves, each receives 1 copy of the log (0 double copies)
    res_110_3, root_110_3, calls_110_3 = _run_with_real_classify_mocked_llm(
        p110, allow_decompose=True
    )
    assert "2024-06-15T" not in root_110_3["text"]
    assert len(res_110_3.task_results) == 3
    assert [c["log_copies"] for c in calls_110_3] == [1, 1, 1]
    assert sum(1 for c in calls_110_3 if c["has_payload"]) == 3
    expected_110_three = 3 * expected_110_single
    actual_110_three = sum(c["input_tokens"] for c in calls_110_3)
    assert abs(actual_110_three - expected_110_three) / expected_110_three <= 0.05

    # 3. mixed_prompt(150) under 8192 context: single-leaf and 3-leaf never send 2+ copies or 413
    _, _, calls_150_1 = _run_with_real_classify_mocked_llm(p150, allow_decompose=False)
    assert len(calls_150_1) == 1
    assert calls_150_1[0]["log_copies"] == 1
    res_150_3, _, calls_150_3 = _run_with_real_classify_mocked_llm(p150, allow_decompose=True)
    assert len(res_150_3.task_results) == 3
    assert [c["log_copies"] for c in calls_150_3] == [1, 1, 1]


def test_root_node_keeps_full_prompt_when_fix_segmentation_off(monkeypatch):
    from gen_test_prompts import mixed_prompt

    monkeypatch.setenv("ROUGE_FIX_SEGMENTATION", "0")
    p40 = mixed_prompt(40)
    monkeypatch.setattr(pipeline, "classify", lambda *a, **kw: classification("mixed_intent"))
    captured = {}

    def tap_decompose(root, *a, **kw):
        captured["text"] = root.text
        return DecompNode("root", root.text, "mixed_intent", 10, 0, resolved_via="int8_fallback", response="ok")

    monkeypatch.setattr(pipeline, "decompose", tap_decompose)
    pipeline.run_pipeline(p40, pipeline_id="off_root")
    assert captured["text"] == p40

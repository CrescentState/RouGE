"""Unit tests for ROUGE_FIX_SHAPE_ROUTER and ROUGE_FIX_LEAF_STOP (default OFF)."""
from __future__ import annotations

from classifier import ClassificationResult, Clause
from DAG.decompose import DecompNode, GenerationResult, get_llm_call_stats, reset_llm_call_count
import pipeline


def _cls(
    clauses: list[tuple[str, str]],
    *,
    payload: str = "",
    agg: str = "mixed_intent",
) -> ClassificationResult:
    return ClassificationResult(
        prompt_id="v4_test",
        clauses=[
            Clause(
                id=i + 1,
                text=text,
                task_type=task_type,
                confidence=0.8,
                margin=0.3,
                token_count=max(1, len(text.split())),
                base_entropy="low" if task_type in {"summarization", "extraction"} else "high",
            )
            for i, (text, task_type) in enumerate(clauses)
        ],
        aggregate_label=agg,
        segmentation_method="sentence_split_conjunction",
        payload=payload,
        payload_token_count=len(payload.split()) if payload else 0,
    )


def test_flags_off_preserve_legacy_caps_and_gate_reason(monkeypatch) -> None:
    monkeypatch.delenv("ROUGE_FIX_SHAPE_ROUTER", raising=False)
    monkeypatch.delenv("ROUGE_FIX_LEAF_STOP", raising=False)
    for tt, expected in (
        ("creative_writing", 640),
        ("code_generation", 640),
        ("summarization", 256),
        ("extraction", 256),
    ):
        node = DecompNode(
            node_id="n0",
            text="t",
            intent_type="simple",
            token_length=10,
            depth=1,
            task_type=tt,
        )
        assert pipeline._leaf_max_tokens(node) == expected

    fake_cls = _cls(
        [
            ("Write a story about a family of 4", "creative_writing"),
            ("list the characters in it", "extraction"),
        ]
    )
    monkeypatch.setattr(pipeline, "classify", lambda *a, **kw: fake_cls)
    fake_gen = lambda prompt, **kw: GenerationResult(
        response="ok", input_tokens=10, generated_tokens=2, max_tokens_used=512, context_size=8192
    )
    monkeypatch.setattr(pipeline, "generate_int8", fake_gen)
    monkeypatch.setattr(pipeline, "generate_int4", fake_gen)
    res = pipeline.run_pipeline("Write a story about a family of 4 and then list the characters in it.")
    assert res.gate_reason is None


def test_shape_router_decisions() -> None:
    # Dependent story + characters -> single call
    should, rule = pipeline._shape_router_decision(
        _cls(
            [
                ("Write a story about a family of 4 members", "creative_writing"),
                ("list the characters in it", "extraction"),
            ]
        )
    )
    assert (should, rule) == (False, "dependent_clause")

    # Dependent "translate it" and "the story generated" -> single call
    assert pipeline._shape_router_decision(
        _cls(
            [
                ("Write a short paragraph about winter", "creative_writing"),
                ("translate it into French", "unknown"),
            ]
        )
    ) == (False, "dependent_clause")
    assert pipeline._shape_router_decision(
        _cls(
            [
                ("Create a story about a cat", "creative_writing"),
                ("give a one line moral of the story generated", "creative_writing"),
            ]
        )
    ) == (False, "dependent_clause")

    # Code + maths + prose independent -> decompose
    assert pipeline._shape_router_decision(
        _cls(
            [
                ("Write a Python function to reverse a list", "code_generation"),
                ("Calculate the derivative of x squared", "unknown"),
                ("Write a short poem about rain", "creative_writing"),
            ]
        )
    ) == (True, "decompose")

    # Two independent code tasks -> decompose
    assert pipeline._shape_router_decision(
        _cls(
            [
                ("Write a Python function to sort numbers", "code_generation"),
                ("Write a SQL query to count active users", "code_generation"),
            ]
        )
    ) == (True, "decompose")

    # Shared log payload prompt -> single call
    assert pipeline._shape_router_decision(
        _cls(
            [
                ("Count the HTTP status codes", "extraction"),
                ("Summarize the incident", "summarization"),
            ],
            payload='2024-06-15T13:00:00Z ERROR status=502 msg="bad"',
        )
    ) == (False, "shared_payload")

    # Single clause / same non-code domain -> single call
    assert pipeline._shape_router_decision(
        _cls([("Summarize the article", "summarization")], agg="simple")
    ) == (False, "single_clause")
    assert pipeline._shape_router_decision(
        _cls(
            [
                ("Summarize chapter 1", "summarization"),
                ("Summarize chapter 2", "summarization"),
            ]
        )
    ) == (False, "same_or_unknown_domain")


def test_shape_router_uses_direct_system_prompt_and_sets_gate_reason(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_SHAPE_ROUTER", "1")
    monkeypatch.delenv("ROUGE_FIX_DIRECT_PROMPT", raising=False)
    monkeypatch.delenv("ROUGE_FIX_DIRECT_PROMPT_CLEAN", raising=False)
    monkeypatch.delenv("ROUGE_DIRECT_PROMPT_STYLE", raising=False)
    fake_cls = _cls(
        [
            ("Create a story about a family of 4 members", "creative_writing"),
            ("list the characters in it", "extraction"),
        ]
    )
    seen = []

    def fake_gen(prompt: str, **kw):
        seen.append(kw)
        return GenerationResult(
            response="Full story here.",
            input_tokens=50,
            generated_tokens=20,
            max_tokens_used=kw["max_tokens"],
            context_size=8192,
        )

    monkeypatch.setattr(pipeline, "classify", lambda *a, **kw: fake_cls)
    monkeypatch.setattr(pipeline, "generate_int8", fake_gen)
    res = pipeline.run_pipeline(
        "Create a story about a family of 4 members and then list the characters in it."
    )
    assert res.gate_reason == "shape_router:dependent_clause"
    assert len(seen) == 1
    assert seen[0]["system_prompt"] == pipeline.DIRECT_SYSTEM_PROMPT
    assert "Begin directly and do not discuss routing" not in seen[0]["system_prompt"]


def test_leaf_stop_constants_and_loop_detector(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_LEAF_STOP", "1")
    expected = {
        "creative_writing": 400,
        "code_generation": 512,
        "code": 512,
        "summarization": 200,
        "extraction": 256,
        "": 256,
    }
    for tt, cap in expected.items():
        node = DecompNode(
            node_id="n0",
            text="t",
            intent_type="simple",
            token_length=10,
            depth=1,
            task_type=tt or None,
        )
        assert pipeline._leaf_max_tokens(node) == cap

    phrase = "the rain falls gently on the quiet street"
    assert pipeline._has_repetition_loop(f"{phrase} {phrase} {phrase}") is True
    assert pipeline._has_repetition_loop(f"{phrase} {phrase}") is False
    assert pipeline._has_repetition_loop("a completely normal short story with varied words") is False


def _run_leaf_stop_case(monkeypatch, *, bad_response: str, gen_tokens: int, max_used: int, timings: dict):
    monkeypatch.setenv("ROUGE_FIX_LEAF_STOP", "1")
    monkeypatch.delenv("ROUGE_FIX_SHAPE_ROUTER", raising=False)
    monkeypatch.setenv("ROUGE_BREAKEVEN", "0")
    reset_llm_call_count()

    orig_prompt = "Write a poem about rain and then explain its theme in two sentences."
    fake_cls = _cls(
        [
            ("Write a poem about rain", "creative_writing"),
            ("explain its theme in two sentences", "summarization"),
        ]
    )
    monkeypatch.setattr(pipeline, "classify", lambda *a, **kw: fake_cls)

    leaf_tree = DecompNode(
        node_id="root",
        text=orig_prompt,
        intent_type="mixed_intent",
        token_length=20,
        depth=0,
        resolved_via="decomposed",
        children=[
            DecompNode(
                node_id="root_n0",
                text="Write a poem about rain",
                intent_type="simple",
                token_length=8,
                depth=1,
                atomic=True,
                resolved_via="leaf",
                task_type="creative_writing",
            ),
            DecompNode(
                node_id="root_n1",
                text="explain its theme in two sentences",
                intent_type="simple",
                token_length=8,
                depth=1,
                atomic=True,
                resolved_via="leaf",
                dependencies=["root_n0"],
                task_type="summarization",
            ),
        ],
    )
    monkeypatch.setattr(pipeline, "decompose", lambda *a, **kw: leaf_tree)

    calls = []

    def fake_int8(prompt: str, **kw):
        calls.append((prompt, kw))
        if kw.get("purpose") == "leaf_stop_fallback":
            return GenerationResult(
                response="Clean fallback poem and theme.",
                input_tokens=40,
                generated_tokens=25,
                max_tokens_used=kw["max_tokens"],
                context_size=8192,
            )
        return GenerationResult(
            response=bad_response,
            input_tokens=30,
            generated_tokens=gen_tokens,
            max_tokens_used=max_used,
            context_size=8192,
            timings=timings,
        )

    monkeypatch.setattr(pipeline, "generate_int8", fake_int8)
    monkeypatch.setattr(pipeline, "generate_int4", fake_int8)
    res = pipeline.run_pipeline(orig_prompt, pipeline_id="ls_test")
    return res, calls, orig_prompt


def test_leaf_stop_fallback_on_capped_leaf(monkeypatch) -> None:
    res, calls, orig_prompt = _run_leaf_stop_case(
        monkeypatch,
        bad_response="A truncated poem ending mid",
        gen_tokens=400,
        max_used=400,
        timings={"finish_reason": "length"},
    )
    assert res.gate_reason == "leaf_stop_fallback"
    assert res.final_answer == "Clean fallback poem and theme."
    # Wasted leaf root_n0 MUST be kept in task_results alongside fallback
    assert [t.node_id for t in res.task_results] == ["root_n0", "root"]
    assert res.task_results[0].generated_tokens == 400
    fb_prompt, fb_kw = calls[-1]
    assert fb_prompt == orig_prompt
    assert fb_kw["system_prompt"] == pipeline.DIRECT_SYSTEM_PROMPT
    assert fb_kw["max_tokens"] == 512
    assert fb_kw["purpose"] == "leaf_stop_fallback"


def test_leaf_stop_fallback_on_looping_leaf(monkeypatch) -> None:
    phrase = "the rain falls gently on the quiet street"
    res, calls, orig_prompt = _run_leaf_stop_case(
        monkeypatch,
        bad_response=f"{phrase} {phrase} {phrase}",
        gen_tokens=30,
        max_used=400,
        timings={"finish_reason": "stop"},
    )
    assert res.gate_reason == "leaf_stop_fallback"
    assert res.final_answer == "Clean fallback poem and theme."
    assert [t.node_id for t in res.task_results] == ["root_n0", "root"]
    assert calls[-1][0] == orig_prompt
    assert calls[-1][1]["max_tokens"] == 512

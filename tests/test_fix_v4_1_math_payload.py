"""Unit tests for v4.1 flags (ROUGE_FIX_MATH_FACTS, ROUGE_FIX_PAYLOAD_SINGLE,
ROUGE_FIX_DIRECT_PROMPT_CLEAN / ROUGE_DIRECT_PROMPT_STYLE) — all default OFF.
"""
from __future__ import annotations

import re
from collections import Counter

from classifier import ClassificationResult, Clause
from classifier.segment import split_payload
from DAG.decompose import DecompNode, GenerationResult
from gen_test_prompts import mixed_prompt
import pipeline


# --------------------------------------------------------------------------- #
# 1. ROUGE_FIX_MATH_FACTS
# --------------------------------------------------------------------------- #

def test_math_facts_safe_parser() -> None:
    assert pipeline._extract_math_facts("Calculate 17% of 2340.") == [
        "The exact result is 397.8."
    ]
    assert pipeline._extract_math_facts("Add 1,250 and 750") == [
        "The exact result is 2000."
    ]
    assert pipeline._extract_math_facts("Subtract 15 from 100") == [
        "The exact result is 85."
    ]
    assert pipeline._extract_math_facts("Multiply 12.5 by 4") == [
        "The exact result is 50."
    ]
    assert pipeline._extract_math_facts("Divide 100 by 8") == [
        "The exact result is 12.5."
    ]
    assert pipeline._extract_math_facts("What is the sum of 10, 20, and 30?") == [
        "The exact result is 60."
    ]
    assert pipeline._extract_math_facts("Compute 12 + 34") == [
        "The exact result is 46."
    ]
    # Ambiguous / unsafe / div-by-zero -> do nothing
    assert pipeline._extract_math_facts("Divide 10 by 0") == []
    assert pipeline._extract_math_facts("Calculate 2 + 3 * 4") == []
    assert pipeline._extract_math_facts("Write a poem about rain") == []


def test_math_facts_flag_off_vs_on_in_leaf_and_direct(monkeypatch) -> None:
    node = DecompNode(
        node_id="n0",
        text="Calculate 17% of 2340.",
        intent_type="simple",
        token_length=8,
        depth=1,
        task_type="unknown",
    )
    monkeypatch.delenv("ROUGE_FIX_MATH_FACTS", raising=False)
    assert "The exact result is 397.8." not in pipeline._leaf_prompt(node, [])

    monkeypatch.setenv("ROUGE_FIX_MATH_FACTS", "1")
    assert "The exact result is 397.8." in pipeline._leaf_prompt(node, [])

    seen = []

    def fake_gen(prompt: str, **kw):
        seen.append(prompt)
        return GenerationResult(
            response="397.8",
            input_tokens=20,
            generated_tokens=3,
            max_tokens_used=kw["max_tokens"],
            context_size=8192,
        )

    monkeypatch.setattr(pipeline, "generate_int8", fake_gen)
    cls = ClassificationResult(
        prompt_id="m1",
        clauses=[
            Clause(
                id=1,
                text="Calculate 17% of 2340.",
                task_type="unknown",
                confidence=0.3,
                margin=0.1,
                token_count=6,
                base_entropy="high",
            )
        ],
        aggregate_label="complex",
        segmentation_method="sentence_split_conjunction",
    )
    monkeypatch.delenv("ROUGE_FIX_MATH_FACTS", raising=False)
    pipeline._direct_answer(
        run_id="r0",
        clean_prompt="Calculate 17% of 2340.",
        classification=cls,
        token_length=6,
        engine="INT8",
        purpose="breakeven_direct",
        resolved_via="breakeven_direct",
        note="n",
        classify_note="c",
    )
    monkeypatch.setenv("ROUGE_FIX_MATH_FACTS", "1")
    pipeline._direct_answer(
        run_id="r1",
        clean_prompt="Calculate 17% of 2340.",
        classification=cls,
        token_length=6,
        engine="INT8",
        purpose="breakeven_direct",
        resolved_via="breakeven_direct",
        note="n",
        classify_note="c",
    )
    assert "The exact result is 397.8." not in seen[0]
    assert "The exact result is 397.8." in seen[1]


# --------------------------------------------------------------------------- #
# 2. ROUGE_FIX_PAYLOAD_SINGLE + Addendum (3 generated logs: seeds 7,8,9; 40/110/150L)
# --------------------------------------------------------------------------- #

def test_payload_single_facts_match_ground_truth_and_cap_raw_lines(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_SEGMENTATION", "1")
    monkeypatch.setenv("ROUGE_FIX_SHAPE_ROUTER", "1")
    monkeypatch.setenv("ROUGE_FIX_PAYLOAD_SINGLE", "1")

    for size, seed in ((40, 7), (110, 8), (150, 9)):
        full_prompt = mixed_prompt(size, seed=seed)
        instr, payload = split_payload(full_prompt)
        lines = payload.splitlines()
        assert len(lines) == size

        # Independent ground truth
        gt_statuses = Counter(re.findall(r"\bstatus=(\d{3})\b", payload))
        gt_sevs = Counter(
            m.upper()
            for m in re.findall(r"\b(ERROR|WARN(?:ING)?|INFO|DEBUG|FATAL|CRITICAL)\b", payload, re.IGNORECASE)
        )
        err_counts: Counter[str] = Counter()
        err_first: dict[str, int] = {}
        for idx, line in enumerate(lines):
            if re.search(r"\b(?:ERROR|FATAL)\b", line, re.IGNORECASE):
                for msg in re.findall(r'\bmsg="([^"]+)"', line):
                    err_counts[msg] += 1
                    err_first.setdefault(msg, idx)
        gt_top_msg = min(err_counts.keys(), key=lambda m: (-err_counts[m], err_first[m]))
        gt_top_count = err_counts[gt_top_msg]

        facts = pipeline._payload_single_facts(payload)
        assert facts.startswith("Exact facts computed from the log (copy these values exactly):")
        assert f'Most frequent error message: "{gt_top_msg}" ({gt_top_count})' in facts

        # Verify status lines sorted by count desc as "<code>: <count>"
        status_lines = [
            ln for ln in facts.splitlines() if re.fullmatch(r"[1-5]\d{2}: \d+", ln)
        ]
        expected_status_lines = [
            f"{code}: {count}"
            for code, count in sorted(gt_statuses.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        assert status_lines == expected_status_lines

        # Verify severity lines as "<LEVEL>: <count>"
        for sev, count in gt_sevs.items():
            assert f"{sev}: {count}" in facts.splitlines()

        # Run full pipeline path with mocked classify + generate_int8
        fake_cls = ClassificationResult(
            prompt_id=f"p_{size}_{seed}",
            clauses=[
                Clause(id=1, text="Count the HTTP status codes", task_type="extraction", confidence=0.8, margin=0.2, token_count=6, base_entropy="low"),
                Clause(id=2, text="list the most frequent error message", task_type="extraction", confidence=0.8, margin=0.2, token_count=6, base_entropy="low"),
                Clause(id=3, text="summarize the incident.", task_type="summarization", confidence=0.8, margin=0.2, token_count=4, base_entropy="low"),
            ],
            aggregate_label="mixed_intent",
            segmentation_method="sentence_split_conjunction",
            payload=payload,
            payload_token_count=size * 25,
        )
        seen = []

        def fake_gen(prompt: str, **kw):
            seen.append((prompt, kw))
            return GenerationResult(
                response="ok",
                input_tokens=100,
                generated_tokens=20,
                max_tokens_used=kw["max_tokens"],
                context_size=8192,
            )

        monkeypatch.setattr(pipeline, "classify", lambda *a, **kw: fake_cls)
        monkeypatch.setattr(pipeline, "generate_int8", fake_gen)
        res = pipeline.run_pipeline(full_prompt, pipeline_id=f"ps_{size}_{seed}")

        assert res.gate_reason == "shape_router:shared_payload"
        assert len(seen) == 1
        sent_prompt, sent_kw = seen[0]
        assert sent_kw["max_tokens"] == 300
        assert sent_kw["system_prompt"] == pipeline.DIRECT_SYSTEM_PROMPT
        assert "Exact facts computed from the log (copy these values exactly):" in sent_prompt
        assert instr.strip() in sent_prompt

        # Never more than 20 raw log lines in the single call
        raw_log_lines = [
            ln for ln in sent_prompt.splitlines() if ln.startswith("2024-06-15T")
        ]
        assert len(raw_log_lines) == 20
        assert lines[0] in sent_prompt
        assert lines[14] in sent_prompt
        assert lines[15] not in sent_prompt
        assert lines[-5] in sent_prompt
        assert lines[-1] in sent_prompt


def test_payload_single_tie_breaks_by_first_occurrence() -> None:
    payload = "\n".join(
        [
            '2024-06-15T13:00:00Z ERROR status=500 msg="beta err"',
            '2024-06-15T13:00:01Z FATAL status=503 msg="alpha err"',
            '2024-06-15T13:00:02Z ERROR status=500 msg="beta err"',
            '2024-06-15T13:00:03Z ERROR status=500 msg="alpha err"',
            '2024-06-15T13:00:04Z INFO status=200 msg="beta err"',
        ]
    )
    facts = pipeline._payload_single_facts(payload)
    # Both beta err and alpha err have 2 ERROR/FATAL occurrences; beta err occurred first
    assert 'Most frequent error message: "beta err" (2)' in facts


def test_payload_single_flag_off_keeps_v4_behavior(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_SEGMENTATION", "1")
    monkeypatch.setenv("ROUGE_FIX_SHAPE_ROUTER", "1")
    monkeypatch.delenv("ROUGE_FIX_PAYLOAD_SINGLE", raising=False)
    full_prompt = mixed_prompt(40, seed=7)
    _, payload = split_payload(full_prompt)
    fake_cls = ClassificationResult(
        prompt_id="p_off",
        clauses=[
            Clause(id=1, text="Count the HTTP status codes", task_type="extraction", confidence=0.8, margin=0.2, token_count=6, base_entropy="low"),
            Clause(id=2, text="summarize the incident.", task_type="summarization", confidence=0.8, margin=0.2, token_count=4, base_entropy="low"),
        ],
        aggregate_label="mixed_intent",
        segmentation_method="sentence_split_conjunction",
        payload=payload,
        payload_token_count=1000,
    )
    seen = []
    monkeypatch.setattr(pipeline, "classify", lambda *a, **kw: fake_cls)
    monkeypatch.setattr(
        pipeline,
        "generate_int8",
        lambda prompt, **kw: (
            seen.append((prompt, kw))
            or GenerationResult(
                response="ok", input_tokens=100, generated_tokens=10, max_tokens_used=kw["max_tokens"], context_size=8192
            )
        ),
    )
    res = pipeline.run_pipeline(full_prompt, pipeline_id="ps_off")
    assert res.gate_reason == "shape_router:shared_payload"
    assert seen[0][1]["max_tokens"] == 512
    assert "Exact facts computed from the log" not in seen[0][0]
    assert len([ln for ln in seen[0][0].splitlines() if ln.startswith("2024-06-15T")]) == 40


# --------------------------------------------------------------------------- #
# 3. ROUGE_FIX_DIRECT_PROMPT_CLEAN & ROUGE_DIRECT_PROMPT_STYLE
# --------------------------------------------------------------------------- #

def test_direct_prompt_style_switch(monkeypatch) -> None:
    monkeypatch.delenv("ROUGE_DIRECT_PROMPT_STYLE", raising=False)
    monkeypatch.delenv("ROUGE_FIX_DIRECT_PROMPT_CLEAN", raising=False)
    assert pipeline._direct_router_system_prompt() == pipeline.DIRECT_SYSTEM_PROMPT

    monkeypatch.setenv("ROUGE_DIRECT_PROMPT_STYLE", "plain")
    assert pipeline._direct_router_system_prompt() == pipeline.DIRECT_SYSTEM_PROMPT

    monkeypatch.setenv("ROUGE_DIRECT_PROMPT_STYLE", "clean")
    clean = pipeline._direct_router_system_prompt()
    assert clean == pipeline.FALLBACK_SYSTEM_PROMPT_CLEAN
    assert "Follow any requested format, ordering, headings, item counts, or schema exactly." in clean

    monkeypatch.delenv("ROUGE_DIRECT_PROMPT_STYLE", raising=False)
    monkeypatch.setenv("ROUGE_FIX_DIRECT_PROMPT_CLEAN", "1")
    assert pipeline._direct_router_system_prompt() == pipeline.FALLBACK_SYSTEM_PROMPT_CLEAN

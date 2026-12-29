"""Unit, evaluation, template, and hook tests for DAG.rule_plan_b (Variant B)."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from classifier import ClassificationResult, Clause
from DAG.decompose import GenerationResult
from DAG import rule_plan_b as rpb
from gen_test_prompts import log_lines
import pipeline

ROOT = Path(__file__).resolve().parents[1]
EVAL_SET_PATH = ROOT / "tests" / "plan_eval" / "plan_eval_set.json"
EVAL_CSV_PATH = ROOT / "evaluation" / "plan_eval" / "B_plan_eval_results.csv"


def _norm_clause(text: str) -> str:
    s = text.lower().strip()
    s = re.sub(r"[^a-z0-9\s%]", "", s)
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------- #
# 1. solve_arithmetic
# --------------------------------------------------------------------------- #

def test_solve_arithmetic_core_and_safety() -> None:
    assert rpb.solve_arithmetic("calculate 17% of 2340") == "397.8"
    assert rpb.solve_arithmetic("calculate 15% of 880") == "132"
    assert rpb.solve_arithmetic("add 1,250 and 750") == "2000"
    assert rpb.solve_arithmetic("subtract 15 from 100") == "85"
    assert rpb.solve_arithmetic("multiply 12.5 by 4") == "50"
    assert rpb.solve_arithmetic("divide 100 by 8") == "12.5"
    assert rpb.solve_arithmetic("12 + 34") == "46"
    assert rpb.solve_arithmetic("Calculate the area of a circle with radius 7") == "153.94"
    assert rpb.solve_arithmetic("convert 72 Fahrenheit to Celsius") == "22.22"
    assert rpb.solve_arithmetic("calculate how many seconds are in 3 days") == "259200"
    # Refuses ambiguous / invalid / unsafe text
    assert rpb.solve_arithmetic("divide 10 by 0") is None
    assert rpb.solve_arithmetic("calculate 2 + 3 * 4") is None
    assert rpb.solve_arithmetic("calculate 10% of 50 and 20% of 100") is None
    assert rpb.solve_arithmetic("how many apples should I buy?") is None
    assert rpb.solve_arithmetic("__import__('os').system('echo hi')") is None
    assert rpb.solve_arithmetic("eval('1+1')") is None


# --------------------------------------------------------------------------- #
# 2. Plan evaluation on plan_eval_set.json (26 prompts) -> B_plan_eval_results.csv
# --------------------------------------------------------------------------- #

def evaluate_plan_set(*, write_csv: bool = True) -> dict:
    data = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    prompts = data["prompts"]
    assert len(prompts) == 26
    log_40 = "\n".join(log_lines(40, seed=7))

    rows = []
    mismatches = []
    dec_ok = 0
    exp_single = 0
    false_splits = 0
    exp_split = 0
    missed_splits = 0
    dep_ok = 0

    clause_total = 0
    clause_text_ok = 0
    type_ok = 0
    diff_ok = 0
    route_ok = 0
    signal_counts: dict[str, int] = {}

    for item in prompts:
        pid = item["id"]
        raw_prompt = item["prompt"].replace("{{LOG_40}}", log_40)
        exp = item["expected"]
        plan = rpb.rules_plan(raw_prompt, classification=None)
        assert plan is not None

        pred_dec = plan["decision"]
        e_dec = exp["decision"]
        ok = pred_dec == e_dec
        if ok:
            dec_ok += 1
        if e_dec == "single":
            exp_single += 1
            if pred_dec == "split":
                false_splits += 1
        else:
            exp_split += 1
            if pred_dec == "single":
                missed_splits += 1

        if plan["deps"] == exp["deps"]:
            dep_ok += 1

        signals = [c.get("signal", "none") for c in plan["clauses"]]
        for sg in signals:
            signal_counts[sg] = signal_counts.get(sg, 0) + 1

        p_clause_match = ""
        if e_dec == "split":
            e_cls = exp["clauses"]
            p_cls = plan["clauses"] if pred_dec == "split" else []
            clause_total += len(e_cls)
            matched_here = 0
            for idx, ec in enumerate(e_cls):
                if idx < len(p_cls):
                    pc = p_cls[idx]
                    if _norm_clause(pc["text"]) == _norm_clause(ec["text"]):
                        clause_text_ok += 1
                        matched_here += 1
                    if pc["type"] == ec["type"]:
                        type_ok += 1
                    if pc["difficulty"] == ec["difficulty"]:
                        diff_ok += 1
                    if pc["route"] == ec["route"]:
                        route_ok += 1
            p_clause_match = f"{matched_here}/{len(e_cls)}"

        notes = ""
        if not ok:
            notes = f"decision mismatch: exp={e_dec} ({exp['reason']}), got={pred_dec} ({plan['reason']})"
            mismatches.append((pid, notes))
        elif e_dec == "split" and p_clause_match != f"{len(exp['clauses'])}/{len(exp['clauses'])}":
            notes = f"clause text mismatch: {p_clause_match}"
            mismatches.append((pid, notes))
        elif e_dec == "split":
            for idx, ec in enumerate(exp["clauses"]):
                pc = plan["clauses"][idx]
                diffs = []
                if pc["type"] != ec["type"]:
                    diffs.append(f"type {pc['type']}!={ec['type']}")
                if pc["difficulty"] != ec["difficulty"]:
                    diffs.append(f"diff {pc['difficulty']}!={ec['difficulty']}")
                if pc["route"] != ec["route"]:
                    diffs.append(f"route {pc['route']}!={ec['route']}")
                if diffs:
                    msg = f"clause[{idx}] {', '.join(diffs)}"
                    notes = (notes + "; " if notes else "") + msg
                    mismatches.append((pid, msg))

        rows.append([
            pid,
            e_dec,
            pred_dec,
            int(ok),
            exp["reason"],
            plan["reason"],
            plan["confidence"],
            len(exp["clauses"]),
            len(plan["clauses"]),
            p_clause_match,
            json.dumps(signals),
            json.dumps(plan["deps"]),
            notes,
        ])

    if write_csv:
        EVAL_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        with EVAL_CSV_PATH.open("w", newline="", encoding="utf-8") as cf:
            w = csv.writer(cf)
            w.writerow([
                "id", "expected_decision", "predicted_decision", "decision_ok",
                "expected_reason", "predicted_reason", "confidence",
                "expected_n_clauses", "predicted_n_clauses", "clause_text_match",
                "signals", "deps", "mismatch_notes",
            ])
            w.writerows(rows)

    metrics = {
        "total": len(prompts),
        "decision_accuracy": dec_ok / len(prompts),
        "false_split_rate": false_splits / exp_single,
        "missed_split_rate": missed_splits / exp_split,
        "clause_text_match_rate": clause_text_ok / max(1, clause_total),
        "type_accuracy": type_ok / max(1, clause_total),
        "difficulty_accuracy": diff_ok / max(1, clause_total),
        "route_accuracy": route_ok / max(1, clause_total),
        "dependency_accuracy": dep_ok / len(prompts),
        "signals": signal_counts,
        "mismatches": mismatches,
    }
    return metrics


def test_plan_eval_set_metrics() -> None:
    m = evaluate_plan_set(write_csv=True)
    print("\n=== VARIANT B PLAN EVAL METRICS ===")
    for k, v in m.items():
        if k != "mismatches":
            print(f"  {k}: {v}")
    print(f"  mismatches ({len(m['mismatches'])}): {m['mismatches']}")
    assert m["decision_accuracy"] >= 0.85
    assert m["false_split_rate"] <= 0.15


# --------------------------------------------------------------------------- #
# 3. Template B (render_join)
# --------------------------------------------------------------------------- #

def test_render_join_cleanup_fences_python_and_idempotent() -> None:
    plan: rpb.RulePlan = {
        "decision": "split",
        "clauses": [
            {"text": "Write a Python function to double x", "type": "code", "difficulty": "hard", "route": "INT8"},
            {"text": "calculate 17% of 2340", "type": "maths", "difficulty": "easy", "route": "PYTHON"},
            {"text": "Summarise photosynthesis in two sentences", "type": "explain", "difficulty": "easy", "route": "INT4"},
            {"text": "List three fruits", "type": "list", "difficulty": "easy", "route": "INT4"},
        ],
        "deps": [],
        "confidence": 1.0,
        "reason": "independent_clauses_different_domains",
    }
    raw_outputs = [
        "Certainly! Here is the code:\n\ndef double(x):\n    return x * 2\n\nLet me know if you need anything else!",
        "397.8",
        "### 3. Explanation: photosynthesis in two sentences\n\nSure! Plants convert sunlight into chemical energy. This also releases oxygen.\n\nI hope this helps!",
        "Certainly!",  # empties completely after filler strip -> must fall back to original!
    ]
    out1 = rpb.render_join(plan, raw_outputs)
    assert out1.startswith("Here are the answers to your 4 requests.")
    assert "### 1. Code: a Python function to double x" in out1
    assert "```python\ndef double(x):\n    return x * 2\n```" in out1
    assert "### 2. Calculation: 17% of 2340\n\n17% of 2340 = 397.8" in out1
    assert "### 3. Explanation: photosynthesis in two sentences\n\nPlants convert sunlight into chemical energy." in out1
    assert "### 4. List: three fruits\n\nCertainly!" in out1  # never empty section
    assert "Let me know" not in out1
    assert "I hope this helps" not in out1
    assert out1.count("### 3. Explanation: photosynthesis in two sentences") == 1
    assert "\n\n---\n\n" in out1

    # Idempotency: rendering twice produces exact same text
    out2 = rpb.render_join(plan, raw_outputs)
    assert out1 == out2


# --------------------------------------------------------------------------- #
# 4. pipeline._rule_plan_hook integration (mocked leaves, zero synthesis)
# --------------------------------------------------------------------------- #

def test_rule_plan_hook_variant_b_template_join(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_PLAN_RULES", "1")
    monkeypatch.setenv("ROUGE_PLAN_VARIANT", "b")
    monkeypatch.setenv("ROUGE_JOIN_TEMPLATE", "1")
    monkeypatch.delenv("ROUGE_FIX_LEAF_STOP", raising=False)

    prompt = "Write a Python function that returns the nth Fibonacci number, then calculate 17% of 2340, then write a two-sentence description of photosynthesis."
    fake_cls = ClassificationResult(
        prompt_id="hook_b",
        clauses=[
            Clause(id=1, text=prompt, task_type="code_generation", confidence=0.7, margin=0.2, token_count=20, base_entropy="high")
        ],
        aggregate_label="mixed_intent",
        segmentation_method="sentence_split_conjunction",
    )
    monkeypatch.setattr(pipeline, "classify", lambda *a, **kw: fake_cls)

    calls = []

    def fake_int8(text: str, **kw):
        calls.append(("INT8", text, kw.get("max_tokens")))
        return GenerationResult("def fib(n): return n", 20, 10, kw["max_tokens"], 8192)

    def fake_int4(text: str, **kw):
        calls.append(("INT4", text, kw.get("max_tokens")))
        return GenerationResult("Plants use sunlight to make food. They release oxygen.", 20, 12, kw["max_tokens"], 8192)

    monkeypatch.setattr(pipeline, "generate_int8", fake_int8)
    monkeypatch.setattr(pipeline, "generate_int4", fake_int4)
    monkeypatch.setattr(pipeline, "_synthesize", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("synthesis must not be called")))

    res = pipeline.run_pipeline(prompt, pipeline_id="rp_b_test")
    assert res.plan_variant == "b"
    assert res.join_mode == "template"
    assert res.n_python_leaves == 1
    assert res.plan_reason == "independent_clauses_different_domains"
    assert len(calls) == 2  # only INT8 (code) + INT4 (explain); PYTHON leaf made 0 calls; no synthesis!
    assert calls[0][0] == "INT8" and calls[0][2] == 400
    assert calls[1][0] == "INT4" and calls[1][2] == 150
    assert "17% of 2340 = 397.8" in res.final_answer
    assert "```python" in res.final_answer


# --------------------------------------------------------------------------- #
# 5. Variant B v1.1: ROUGE_PLAN_ELLIPSIS & ROUGE_PLAN_CHECKS
# --------------------------------------------------------------------------- #

def test_v1_1_ellipsis_expansion_and_missing_antecedent(monkeypatch) -> None:
    # Flag OFF -> no leaf_text added
    monkeypatch.delenv("ROUGE_PLAN_ELLIPSIS", raising=False)
    mp02_prompt = "Write a Python function that reverses a string and another that checks whether a number is prime."
    plan_off = rpb.rules_plan(mp02_prompt)
    assert plan_off is not None and plan_off["decision"] == "split"
    assert "leaf_text" not in plan_off["clauses"][1]

    # Flag ON -> mp02 expands leaf_text while keeping clause["text"] unchanged
    monkeypatch.setenv("ROUGE_PLAN_ELLIPSIS", "1")
    plan_on = rpb.rules_plan(mp02_prompt)
    assert plan_on is not None and plan_on["decision"] == "split"
    assert plan_on["clauses"][1]["text"] == "another that checks whether a number is prime"
    assert plan_on["clauses"][1]["leaf_text"] == "Write a Python function that checks whether a number is prime"
    assert plan_on["clauses"][1]["expanded_from"] == "Write a Python function that reverses a string"

    # No confident antecedent -> confidence drops by 0.3 (and returns single if < 0.6)
    monkeypatch.setenv("ROUGE_PLAN_ELLIPSIS", "1")
    no_ant = rpb.rules_plan("Hello there and another that checks primes.")
    assert no_ant is not None and no_ant["decision"] == "single"
    assert no_ant["confidence"] < 0.6
    assert rpb.expand_ellipsis("Hello", "another that checks primes") is None


def test_v1_1_constraint_detection_and_checks() -> None:
    assert ("sentences", 2) in rpb.detect_constraints("write a two-sentence description of photosynthesis")
    assert ("sentences", 3) in rpb.detect_constraints("explain DNS in 3 sentences")
    assert ("lines", 1) in rpb.detect_constraints("write a one-line quiz question")
    assert ("lines", 6) in rpb.detect_constraints("give a 6-line Python example")
    assert ("list_items", 5) in rpb.detect_constraints("List 5 fruits")
    assert ("list_items", 3) in rpb.detect_constraints("Give me 3 tips")
    assert ("max_words", 50) in rpb.detect_constraints("explain gravity in 50 words")

    # Sentence check pass & fail
    assert rpb.check_leaf_output("in 2 sentences", "First sentence. Second sentence.")[0] is True
    assert rpb.check_leaf_output("in 2 sentences", "Only one sentence.")[0] is False
    # Line check pass & fail
    assert rpb.check_leaf_output("one-line question", "What is water?")[0] is True
    assert rpb.check_leaf_output("one-line question", "Line one.\nLine two.")[0] is False
    # List item check pass & fail
    assert rpb.check_leaf_output("List 3 items", "1. A\n2. B\n3. C")[0] is True
    assert rpb.check_leaf_output("List 3 items", "1. A\n2. B")[0] is False
    # Word limit pass & fail
    assert rpb.check_leaf_output("in 5 words", "One two three four")[0] is True
    assert rpb.check_leaf_output("in 5 words", "One two three four five six")[0] is False
    # Meta-text detector
    assert rpb.is_meta_text("write a prime checker", "The task is to write a prime checker.") is True
    assert rpb.is_meta_text("explain DNS", "I will explain DNS clearly.") is True
    assert rpb.is_meta_text("write a poem", "As an AI language model, I cannot.") is True
    assert rpb.is_meta_text(
        "write a function that checks whether a number is prime",
        "function that checks whether a number is prime",
    ) is True
    assert rpb.is_meta_text("write a prime checker", "def is_prime(n): return n > 1") is False


def test_v1_1_retry_logic_int4_to_int8_and_max_one_retry(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_PLAN_RULES", "1")
    monkeypatch.setenv("ROUGE_PLAN_VARIANT", "b")
    monkeypatch.setenv("ROUGE_JOIN_TEMPLATE", "1")
    monkeypatch.setenv("ROUGE_PLAN_CHECKS", "1")
    monkeypatch.setenv("ROUGE_PLAN_ELLIPSIS", "1")

    prompt = "Summarise the water cycle in two sentences and also calculate 15% of 880."
    fake_cls = ClassificationResult(
        prompt_id="retry1",
        clauses=[Clause(id=1, text=prompt, task_type="summarization", confidence=0.8, margin=0.2, token_count=12, base_entropy="low")],
        aggregate_label="mixed_intent",
        segmentation_method="sentence_split_conjunction",
    )
    monkeypatch.setattr(pipeline, "classify", lambda *a, **kw: fake_cls)

    calls = []

    def fake_int4(text: str, **kw):
        calls.append(("INT4", text))
        # Fail 2-sentence check on INT4 (1 sentence only)
        return GenerationResult("Water evaporates and falls as rain.", 20, 9, kw["max_tokens"], 8192)

    def fake_int8(text: str, **kw):
        calls.append(("INT8", text))
        # Pass on INT8 retry (2 sentences)
        return GenerationResult("Water evaporates into clouds. It then falls back as rain.", 20, 14, kw["max_tokens"], 8192)

    monkeypatch.setattr(pipeline, "generate_int4", fake_int4)
    monkeypatch.setattr(pipeline, "generate_int8", fake_int8)
    res = pipeline.run_pipeline(prompt, pipeline_id="retry_i4")
    assert len(calls) == 2
    assert calls[0][0] == "INT4" and calls[1][0] == "INT8"
    assert calls[0][1] == calls[1][1]  # INT4->INT8 uses same prompt
    assert res.n_leaf_retries == 1
    assert res.retry_tokens == 9
    assert res.check_failed_clauses == []

    # INT8 fail -> stronger retry once, still fail -> check_failed=True, max 1 retry
    calls.clear()
    mp02 = "Write a Python function that reverses a string and another that checks whether a number is prime."
    fake_cls2 = ClassificationResult(
        prompt_id="retry2",
        clauses=[Clause(id=1, text=mp02, task_type="code_generation", confidence=0.8, margin=0.2, token_count=12, base_entropy="high")],
        aggregate_label="mixed_intent",
        segmentation_method="sentence_split_conjunction",
    )
    monkeypatch.setattr(pipeline, "classify", lambda *a, **kw: fake_cls2)

    def fake_int8_bad(text: str, **kw):
        calls.append(("INT8", text))
        if "checks whether a number is prime" in text:
            return GenerationResult("The task is to execute a task.", 20, 7, kw["max_tokens"], 8192)
        return GenerationResult("def reverse_string(s): return s[::-1]", 20, 10, kw["max_tokens"], 8192)

    monkeypatch.setattr(pipeline, "generate_int8", fake_int8_bad)
    res2 = pipeline.run_pipeline(mp02, pipeline_id="retry_i8")
    assert res2.n_leaf_retries == 1
    assert res2.retry_tokens == 7
    assert res2.check_failed_clauses == ["rp_1"]
    assert len(calls) == 3  # rp_0 (1) + rp_1 (1 + 1 retry)
    assert "(no valid code produced)" in res2.final_answer
    assert "```\nThe task is" not in res2.final_answer


def test_v1_1_render_join_does_not_fence_plain_sentence(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_PLAN_CHECKS", "1")
    plan: rpb.RulePlan = {
        "decision": "split",
        "clauses": [
            {"text": "another that checks whether a number is prime", "type": "code", "difficulty": "hard", "route": "INT8"}
        ],
        "deps": [],
        "confidence": 0.9,
        "reason": "test",
    }
    out = rpb.render_join(plan, ["The task is to execute a task that checks whether a number is prime."])
    assert "```" not in out
    assert "(no valid code produced)" in out
    assert rpb.render_join(plan, ["The task is to execute a task that checks whether a number is prime."]) == out


def test_v1_1_plan_eval_off_and_on_csv(monkeypatch) -> None:
    monkeypatch.delenv("ROUGE_PLAN_ELLIPSIS", raising=False)
    monkeypatch.delenv("ROUGE_PLAN_CHECKS", raising=False)
    off_metrics = evaluate_plan_set(write_csv=False)
    assert off_metrics["decision_accuracy"] == 1.0
    assert off_metrics["clause_text_match_rate"] == 1.0

    monkeypatch.setenv("ROUGE_PLAN_ELLIPSIS", "1")
    monkeypatch.setenv("ROUGE_PLAN_CHECKS", "1")
    on_metrics = evaluate_plan_set(write_csv=False)
    assert on_metrics["decision_accuracy"] == 1.0
    assert on_metrics["false_split_rate"] == 0.0
    assert on_metrics["missed_split_rate"] == 0.0
    assert on_metrics["clause_text_match_rate"] == 1.0
    assert on_metrics["type_accuracy"] == 1.0
    assert on_metrics["difficulty_accuracy"] == 1.0
    assert on_metrics["route_accuracy"] == 1.0

    # Save v1.1 eval CSV with flags ON
    out_csv = ROOT / "evaluation" / "plan_eval" / "B_plan_eval_results_v1_1.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    log_40 = "\n".join(log_lines(40, seed=7))
    with out_csv.open("w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow([
            "id", "expected_decision", "predicted_decision", "decision_ok",
            "expected_reason", "predicted_reason", "confidence",
            "expanded_clauses", "signals", "deps",
        ])
        for item in data["prompts"]:
            plan = rpb.rules_plan(item["prompt"].replace("{{LOG_40}}", log_40))
            assert plan is not None
            exp_cls = [
                {"text": c["text"], "leaf_text": c["leaf_text"]}
                for c in plan["clauses"] if "leaf_text" in c
            ]
            w.writerow([
                item["id"], item["expected"]["decision"], plan["decision"],
                int(plan["decision"] == item["expected"]["decision"]),
                item["expected"]["reason"], plan["reason"], plan["confidence"],
                json.dumps(exp_cls), json.dumps([c.get("signal", "none") for c in plan["clauses"]]),
                json.dumps(plan["deps"]),
            ])

"""Tests for test_reset DAG dependency execution, slim prompts, and UI edges."""
from __future__ import annotations

import importlib
import sys
import types
from types import SimpleNamespace

from classifier import ClassificationResult, Clause
from DAG.decompose import GenerationResult
from DAG import rule_plan_b as rpb
import pipeline


def test_topo_order_and_cycle_safe() -> None:
    assert rpb.topo_order(3, [[2, 0], [1, 0]]) == [0, 1, 2]
    assert rpb.topo_order(3, [[0, 2], [2, 1]]) == [1, 2, 0]
    assert sorted(rpb.topo_order(2, [[0, 1], [1, 0]])) == [0, 1]


def test_dependent_dag_plans_and_refinement_guard(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_PLAN_DAG_DEPS", "1")
    monkeypatch.setenv("ROUGE_PLAN_SLIM", "1")

    demo = rpb.rules_plan("create a short story and list out the characters. Also, a one line moral")
    assert demo is not None and demo["decision"] == "split" and demo["reason"] == "dependent_dag"
    assert demo["deps"] == [[1, 0], [2, 0]]
    assert [c["route"] for c in demo["clauses"]] == ["INT8", "INT4", "INT4"]

    mp09 = rpb.rules_plan(
        "Can you help me with an assignment by creating a story about a family of 4 members "
        "and then list the characters in it. Also, a one line moral of the story generated."
    )
    assert mp09 is not None and mp09["decision"] == "split" and mp09["reason"] == "dependent_dag"
    assert mp09["deps"] == [[1, 0], [2, 0]]

    mp10 = rpb.rules_plan("Write a haiku about winter and then translate it into Spanish.")
    assert mp10 is not None and mp10["decision"] == "split" and mp10["reason"] == "dependent_dag"
    assert mp10["deps"] == [[1, 0]]
    assert [c["route"] for c in mp10["clauses"]] == ["INT8", "INT8"]

    mp14 = rpb.rules_plan("Summarise the water cycle and then write a one-line quiz question.")
    assert mp14 is not None and mp14["decision"] == "split" and mp14["reason"] == "dependent_dag"
    assert mp14["deps"] == [[1, 0]]
    assert [c["route"] for c in mp14["clauses"]] == ["INT4", "INT4"]

    mp22 = rpb.rules_plan("Write a function to compute factorial. Also, make the function recursive.")
    assert mp22 is not None and mp22["decision"] == "single" and mp22["reason"] == "dependent_refinement"


def test_slim_list_check_and_regex_budget(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_PLAN_SLIM", "1")
    ok_lines, _ = rpb.check_leaf_output("List five fruits", "Apple\nBanana\nCherry\nGrape\nOrange", "list")
    assert ok_lines
    ok_csv, _ = rpb.check_leaf_output("List five fruits", "apple, banana, cherry, grape, orange", "list")
    assert ok_csv
    bad, _ = rpb.check_leaf_output("List five fruits", "Apple\nBanana\nCherry", "list")
    assert not bad

    plan = rpb.rules_plan("Explain what DNS is in one sentence, and write a regex that matches an email address.")
    assert plan is not None and plan["decision"] == "split"
    assert plan["clauses"][1]["max_tokens"] == 64
    assert "Here are the answers" not in rpb.render_join(plan, ["DNS translates names.", "^a@b.c$"])


def test_hook_executes_deps_in_order_and_ui_draws_dep_edge(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_PLAN_RULES", "1")
    monkeypatch.setenv("ROUGE_PLAN_VARIANT", "b")
    monkeypatch.setenv("ROUGE_JOIN_TEMPLATE", "1")
    monkeypatch.setenv("ROUGE_PLAN_DAG_DEPS", "1")
    monkeypatch.setenv("ROUGE_PLAN_SLIM", "1")
    monkeypatch.setenv("ROUGE_PLAN_CHECKS", "1")

    seen_calls: list[tuple[str, str, str]] = []

    def fake_gen(engine: str):
        def _inner(prompt: str, request_id: str, system_prompt: str, max_tokens: int, purpose: str):
            seen_calls.append((engine, request_id, prompt))
            if request_id.endswith(":rp_0"):
                txt = "Snow falls softly now,\nCold wind whispers through pines,\nSilent winter sleeps."
            else:
                txt = "La nieve cae suave,\nEl viento frio susurra,\nDuerme el invierno."
            return GenerationResult(
                response=txt,
                input_tokens=20,
                generated_tokens=15,
                max_tokens_used=max_tokens,
            )
        return _inner

    monkeypatch.setattr(pipeline, "generate_int8", fake_gen("INT8"))
    monkeypatch.setattr(pipeline, "generate_int4", fake_gen("INT4"))

    cls = ClassificationResult(
        prompt_id="t1",
        clauses=[
            Clause(id=1, text="Write a haiku about winter", token_count=6, task_type="creative_writing", confidence=0.8, margin=0.2, base_entropy="low"),
            Clause(id=2, text="translate it into Spanish", token_count=5, task_type="unknown", confidence=0.4, margin=0.05, base_entropy="high"),
        ],
        aggregate_label="mixed_intent",
        segmentation_method="sentence_split_conjunction",
    )
    res = pipeline._rule_plan_hook("t1", "Write a haiku about winter and then translate it into Spanish.", cls, "ok")
    assert res is not None
    assert len(seen_calls) == 2
    assert "Snow falls softly now" in seen_calls[1][2]  # downstream leaf received upstream output
    assert res.tree.children[1].dependencies == ["rp_0"]

    fake_st = types.ModuleType("streamlit")
    fake_st.set_page_config = lambda **_: None
    fake_st.cache_resource = lambda **_: (lambda fn: fn)
    for name in ("title", "markdown", "divider", "caption", "subheader", "success", "dataframe", "code", "write"):
        setattr(fake_st, name, lambda *a, **k: None)
    fake_st.text_area = lambda *a, **k: ""
    fake_st.toggle = lambda *a, **k: False
    fake_st.button = lambda *a, **k: False
    fake_st.session_state = {}
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    import classifier
    monkeypatch.setattr(classifier, "get_backend", lambda: "minilm")
    sys.modules.pop("ui", None)
    ui = importlib.import_module("ui")
    chart = ui.build_rule_plan_mermaid_chart(res)
    assert "node_rp_0 -. context .-> node_rp_1" in chart


def test_downstream_requirements_and_table_chain(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_PLAN_DAG_DEPS", "1")
    monkeypatch.setenv("ROUGE_PLAN_SLIM", "1")
    monkeypatch.delenv("ROUGE_EQUAL_CAPS", raising=False)
    prompt = (
        "create a short story based on hill climbing and list out the characters. "
        "Also, a table about feature of the characters such as eyes,nose,hair,etc."
    )
    plan = rpb.rules_plan(prompt)
    assert plan is not None and plan["decision"] == "split" and plan["reason"] == "dependent_dag"
    assert [1, 0] in plan["deps"]
    assert [2, 0] in plan["deps"]
    assert [2, 1] in plan["deps"]
    assert plan["clauses"][0]["max_tokens"] == 512
    hint = rpb.downstream_requirements_hint(plan["clauses"], plan["deps"], 0)
    assert "3 distinct named characters" in hint
    assert "180-260 words" in hint
    assert "eyes,nose,hair" in hint
    plain_story = rpb.rules_plan("create a short story based on hill climbing and list out the characters.")
    assert plain_story is not None and plain_story["clauses"][0]["max_tokens"] == 450
    assert "180-260 words" in rpb.slim_leaf_system_prompt("creative", plain_story["clauses"][0]["text"])
    assert "3 distinct named characters" in rpb.downstream_requirements_hint(
        plain_story["clauses"], plain_story["deps"], 0
    )
    family_story = rpb.rules_plan("create a story about a family of 4 members and list the characters in it.")
    assert family_story is not None
    assert rpb.downstream_requirements_hint(family_story["clauses"], family_story["deps"], 0) == ""
    assert "complete Markdown table" in rpb.slim_leaf_system_prompt("list", plan["clauses"][2]["text"])

    ok_bad, why = rpb.check_leaf_output(plan["clauses"][2]["text"], "| Name | Eyes | Nose | Hair |\n|---|---|---|---|\n| John | | | |", "list")
    assert not ok_bad and why == "table_blank_cell"
    ok_good, _ = rpb.check_leaf_output(plan["clauses"][2]["text"], "| Name | Eyes | Nose | Hair |\n|---|---|---|---|\n| Maya | Brown | Small | Black |", "list")
    assert ok_good

    joined = rpb.render_join(plan, ["Story.", "Maya", "| Name | Eyes | Nose | Hair |\n|---|---|---|---|\n| Maya | Brown | Small | Black |"])
    assert "### 2. List: the characters" in joined
    assert "### 3. Table: feature of the characters" in joined


def test_real_world_fixes(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_PLAN_DAG_DEPS", "1")
    monkeypatch.setenv("ROUGE_PLAN_SLIM", "1")

    # 1. Bullet formatting for plain multi-line lists
    list_plan = rpb.rules_plan("List five fruits, then write a haiku about autumn, and convert 72 Fahrenheit to Celsius.")
    assert list_plan is not None
    rendered_list = rpb.render_join(list_plan, ["Apple\nBanana\nCherry", "Leaves fall", "22.22"])
    assert "- Apple\n- Banana\n- Cherry" in rendered_list

    # 2. Bash `find /path -name` counts as valid code
    assert rpb.looks_like_code('find /path/to/search -name "*.log" -mtime -7')

    # 3. Inline bulleted meeting notes detected as shared_payload
    notes = "Summarize these meeting notes and list all action items with owners:\n- Priya: fix login\n- Dev: rotate keys\n- Ananya: send deck"
    p_notes = rpb.rules_plan(notes)
    assert p_notes is not None and p_notes["decision"] == "single" and p_notes["reason"] == "shared_payload"

    # 4. Arithmetic verbs + cross-clause links + factual INT8 routing
    p_disc = rpb.rules_plan("Calculate 15% of 4,800 and draft a short message telling the customer their discount amount.")
    assert p_disc is not None and p_disc["decision"] == "split" and p_disc["deps"] == [[1, 0]]
    assert p_disc["clauses"][0]["route"] == "PYTHON"

    p_code = rpb.rules_plan("Write a Python function to parse a CSV string into a list of dicts and explain how it handles missing values.")
    assert p_code is not None and p_code["decision"] == "split" and p_code["deps"] == [[1, 0]]

    p_cookies = rpb.rules_plan("Explain how HTTP cookies differ from localStorage in two sentences, and write a one-line quiz question about it.")
    assert p_cookies is not None and p_cookies["clauses"][0]["route"] == "INT8"

    p_work = rpb.rules_plan("Suggest a 3-day beginner home workout plan with no equipment, and make a table showing the day, target muscle group, and duration.")
    assert p_work is not None and p_work["decision"] == "split"
    assert "named characters" not in rpb.downstream_requirements_hint(p_work["clauses"], p_work["deps"], 0)


def test_env_reset_cache_payload(monkeypatch) -> None:
    decompose = importlib.import_module("DAG.decompose")

    captured: list[dict] = []

    class _FakeResp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {"response": "ok", "input_tokens": 5, "generated_tokens": 2, "max_tokens_used": 16}

    monkeypatch.setattr(decompose.requests, "post", lambda url, json, timeout: (captured.append(json), _FakeResp())[1])

    monkeypatch.delenv("ROUGE_RESET_CACHE", raising=False)
    decompose.generate_int4("hi", request_id="t0", system_prompt="s", max_tokens=16)
    assert "reset_cache" not in captured[-1]

    monkeypatch.setenv("ROUGE_RESET_CACHE", "1")
    decompose.generate_int4("hi", request_id="t1", system_prompt="s", max_tokens=16)
    assert captured[-1]["reset_cache"] is True


def test_equal_caps_and_general_length_constraints(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_EQUAL_CAPS", "1")
    monkeypatch.setenv("ROUGE_PLAN_SLIM", "1")
    monkeypatch.setenv("ROUGE_PLAN_DAG_DEPS", "1")

    assert rpb.dynamic_max_tokens("hello") == 1024
    assert rpb.dynamic_max_tokens("Write a detailed story with 1500 words") == 2378
    assert rpb.dynamic_max_tokens("Write a 1,500-word essay") == 2378
    assert rpb.dynamic_max_tokens("Write 8 paragraphs about space") == 1568
    assert rpb.dynamic_max_tokens("List 30 interview questions") == 1478
    assert rpb.dynamic_max_tokens("Write a 10000 word novel") == 4096  # clamped safely

    assert rpb.detect_constraints("Write a detailed story with 1500 words") == [("target_words", 1500)]
    assert "approximately 1500 words" in rpb.constraint_hint("Write a detailed story with 1500 words")
    assert rpb.detect_constraints("Summarize in at most 120 words") == [("max_words", 120)]
    assert "at most 120 words" in rpb.constraint_hint("Summarize in at most 120 words")
    for ceiling_prompt, exp_n in [
        ("Write a story under 500 words", 500),
        ("Write a story in only 500 words", 500),
        ("Write a story, 500 words only", 500),
        ("Write a story 500 words max", 500),
        ("Write a story 300 words or fewer", 300),
        ("Write a story below 250 words", 250),
        ("Write a story no more than 150 words", 150),
    ]:
        assert rpb.detect_constraints(ceiling_prompt) == [("max_words", exp_n)], ceiling_prompt

    long_prose = "First sentence has five words. Second sentence also has five. Third sentence pushes way past ten words right here."
    trimmed = rpb.trim_to_word_limit(long_prose, 12)
    assert len(trimmed.split()) <= 12
    assert trimmed.endswith(".")

    sp = rpb.slim_leaf_system_prompt("creative", "Write a detailed story with 1500 words")
    assert "180-260" not in sp
    assert "requested length" in sp

    plan = rpb.rules_plan("Write a detailed story with 1500 words based on hill climbing and list out the characters.")
    assert plan is not None and plan["decision"] == "split"
    assert plan["clauses"][0]["max_tokens"] == 2378
    assert plan["clauses"][1]["max_tokens"] == 1024
    assert "180-260" not in rpb.downstream_requirements_hint(plan["clauses"], plan["deps"], 0)


def test_refined_real_world_dag_planner(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_PLAN_DAG_DEPS", "1")
    monkeypatch.setenv("ROUGE_PLAN_SLIM", "1")
    monkeypatch.setenv("ROUGE_PLAN_ELLIPSIS", "1")
    monkeypatch.setenv("ROUGE_EQUAL_CAPS", "1")

    # 1. DevOps/YAML/Dockerfile lexicon + code detection
    p1 = rpb.rules_plan(
        "Write a Dockerfile snippet to run a minimal FastAPI app on port 8000, "
        "calculate 28% of 14,500, and explain blue-green deployment in two sentences."
    )
    assert p1 is not None and p1["decision"] == "split" and p1["deps"] == []
    assert [c["route"] for c in p1["clauses"]] == ["INT8", "PYTHON", "INT4"]
    assert rpb.looks_like_code("FROM python:3.11-slim\nWORKDIR /app\nEXPOSE 8000")
    assert rpb.looks_like_code("apiVersion: autoscaling/v2\nkind: HorizontalPodAutoscaler")

    # 2. SQL "users table" must NOT be mistaken for a Markdown output table
    assert not rpb.is_table_clause("Write a PostgreSQL query to find duplicate email addresses in a users table")
    assert rpb.is_table_clause("create a table mapping each risk to a practical mitigation")
    p3 = rpb.rules_plan(
        "Write a PostgreSQL query to find duplicate email addresses in a users table "
        "and another that deletes rows older than 90 days."
    )
    assert p3 is not None and p3["decision"] == "split"
    assert [c["type"] for c in p3["clauses"]] == ["code", "code"]
    assert p3["clauses"][1]["leaf_text"] == "Write a PostgreSQL query that deletes rows older than 90 days"

    # 3. 4-clause story -> list -> table -> moral chain (with clean leaf_text, no double verb)
    p5 = rpb.rules_plan(
        "Write a short story about a lighthouse keeper during a storm, "
        "list the characters, make a table with each character's role and main trait, "
        "and give a one-line moral."
    )
    assert p5 is not None and p5["decision"] == "split" and p5["reason"] == "dependent_dag"
    assert len(p5["clauses"]) == 4
    assert [1, 0] in p5["deps"] and [2, 0] in p5["deps"] and [2, 1] in p5["deps"] and [3, 0] in p5["deps"]
    assert not p5["clauses"][2]["leaf_text"].lower().startswith("create make")
    joined = rpb.render_join(p5, ["Story.", "Mara", "| Character | Role | Trait |\n|---|---|---|\n| Mara | Keeper | Brave |", "Be brave."])
    assert "### 3. Table: each character's role and main trait" in joined

    # 4. Non-story producer -> list -> table chain (0 -> 1 -> 2)
    p6 = rpb.rules_plan(
        "Outline a small campus bike-rental startup idea, list 4 main risks, "
        "and create a table mapping each risk to a practical mitigation."
    )
    assert p6 is not None and p6["decision"] == "split" and p6["reason"] == "dependent_dag"
    assert [1, 0] in p6["deps"] and [2, 0] in p6["deps"] and [2, 1] in p6["deps"]

    # 5. Headline links back to original English announcement, NOT Spanish translation
    p7 = rpb.rules_plan(
        "Write a short product announcement for a noise-canceling headset in 60 words, "
        "then translate it into Spanish and give a 5-word headline for it."
    )
    assert p7 is not None and p7["decision"] == "split"
    assert [1, 0] in p7["deps"] and [2, 0] in p7["deps"]

    # 6. Story -> suspects dependency
    p8 = rpb.rules_plan("Write a thriller story about a missing subway train under 250 words and list the suspects.")
    assert p8 is not None and p8["decision"] == "split" and p8["deps"] == [[1, 0]]

    # 7. Inline JSON payload stays single (shared_payload)
    p12 = rpb.rules_plan(
        'Given this payload, write a Python Pydantic model for it and explain which fields should be optional:\n'
        '{"order_id": "ORD-99", "customer": "Rohan", "items": [{"sku": "A1", "qty": 2}], "discount": null}'
    )
    assert p12 is not None and p12["decision"] == "single" and p12["reason"] == "shared_payload"

    # 8. Cross-clause numeric/logistics chain (12 people -> catering cost -> Slack reminder)
    p14 = rpb.rules_plan(
        "Plan a one-day team offsite schedule for 12 people in Bengaluru, "
        "calculate the total catering cost if it is 850 per person, and draft a reminder message for Slack."
    )
    assert p14 is not None and p14["decision"] == "split" and p14["reason"] == "dependent_dag"
    assert [1, 0] in p14["deps"] and [2, 0] in p14["deps"] and [2, 1] in p14["deps"]

    # 9. Tightly coupled tradeoff/evaluation stays single (overlapping_subtasks)
    p15 = rpb.rules_plan(
        "Evaluate whether a small startup should use a monolith or microservices for an MVP, "
        "list the deciding factors, and recommend one with reasoning."
    )
    assert p15 is not None and p15["decision"] == "single" and p15["reason"] == "overlapping_subtasks"

    # 10. Code + pytest for "that same function" MUST have a dependency
    p16 = rpb.rules_plan(
        "Write a Python function to validate a strong password and then add unit tests using pytest for that same function."
    )
    assert p16 is not None and p16["decision"] == "split" and p16["deps"] == [[1, 0]]

    # 11. Domain fixes for quiz question & summary for slack
    p_quiz = rpb.rules_plan("Explain how HTTP cookies differ from localStorage in two sentences, and write a one-line quiz question about it.")
    assert p_quiz is not None and p_quiz["clauses"][1]["type"] == "explain"
    p_ops = rpb.rules_plan("hey can u write a short bug report for the checkout page crashing on empty cart, also give a 2 sentence summary for slack and calculate 35% of 240")
    assert p_ops is not None and p_ops["clauses"][1]["type"] == "explain"

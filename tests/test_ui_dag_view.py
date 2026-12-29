"""Unit checks for Phase 2 rule-plan Mermaid DAG rendering in ui.py."""
from __future__ import annotations

import contextlib
import importlib
import sys
import types
from types import SimpleNamespace


def _load_ui(monkeypatch):
    fake_st = types.ModuleType("streamlit")
    fake_st.set_page_config = lambda **_: None
    fake_st.cache_resource = lambda **_: (lambda fn: fn)
    fake_st.title = lambda *a, **k: None
    fake_st.markdown = lambda *a, **k: None
    fake_st.divider = lambda *a, **k: None
    fake_st.text_area = lambda *a, **k: ""
    fake_st.toggle = lambda *a, **k: False
    fake_st.caption = lambda *a, **k: None
    fake_st.button = lambda *a, **k: False
    fake_st.subheader = lambda *a, **k: None
    fake_st.success = lambda *a, **k: None
    fake_st.dataframe = lambda *a, **k: None
    fake_st.tabs = lambda labels: [contextlib.nullcontext() for _ in labels]
    fake_st.code = lambda *a, **k: None
    fake_st.write = lambda *a, **k: None
    fake_st.session_state = {}
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    import classifier

    monkeypatch.setattr(classifier, "get_backend", lambda: "minilm")
    sys.modules.pop("ui", None)
    return importlib.import_module("ui"), fake_st


def test_rule_plan_phase2_renders_task_boxes_and_caption(monkeypatch) -> None:
    ui, fake_st = _load_ui(monkeypatch)
    emitted_md: list[str] = []
    emitted_cap: list[str] = []
    fake_st.markdown = lambda text, **_: emitted_md.append(text)
    fake_st.caption = lambda text, **_: emitted_cap.append(text)
    monkeypatch.setattr(ui, "st", fake_st)

    long_instr = "Write a Python function that reverses a string carefully and completely"
    tree = SimpleNamespace(
        node_id="root", text="full prompt", atomic=False, resolved_via="rule_plan",
        children=[], dependencies=[],
    )
    tasks = [
        SimpleNamespace(node_id="rp_0", engine="INT8", instruction=long_instr, resolved_via="leaf", input_tokens=20, generated_tokens=40, response="def rev(s): pass"),
        SimpleNamespace(node_id="rp_1", engine="PYTHON", instruction="calculate 17% of 2340", resolved_via="python", input_tokens=0, generated_tokens=0, response="397.8"),
    ]
    res = SimpleNamespace(
        classification=SimpleNamespace(aggregate_label="mixed_intent", clauses=[]),
        tree=tree,
        task_results=tasks,
        plan_variant="b",
        plan_reason="independent_clauses_different_domains",
        plan_confidence=0.95,
        join_mode="template",
    )
    ui.render_middleware_details(SimpleNamespace(pipeline_result=res))

    chart = emitted_md[0]
    assert "node_root --> node_rp_0" in chart
    assert "node_root --> node_rp_1" in chart
    assert f"rp_0 | INT8<br>{long_instr[:40]}" in chart
    assert "rp_1 | PYTHON (no model call)<br>calculate 17% of 2340" in chart
    assert any(
        "plan_reason: independent_clauses_different_domains" in c
        and "plan_confidence: 0.95" in c
        and "join_mode: template" in c
        for c in emitted_cap
    )

    # Without plan_variant, rendering falls back unchanged to build_mermaid_chart(result.tree)
    emitted_md.clear()
    emitted_cap.clear()
    res_no_plan = SimpleNamespace(
        classification=SimpleNamespace(aggregate_label="single_intent", clauses=[]),
        tree=tree,
        task_results=tasks,
        plan_variant=None,
        plan_reason=None,
        plan_confidence=None,
        join_mode=None,
    )
    ui.render_middleware_details(SimpleNamespace(pipeline_result=res_no_plan))
    assert emitted_md[0] == f"```mermaid\n{ui.build_mermaid_chart(tree)}\n```"
    assert all("plan_reason:" not in c for c in emitted_cap)

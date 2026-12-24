"""Unit tests for ROUGE_FIX_LEAF_FACTS (default OFF)."""
from __future__ import annotations

import json
import re

import pipeline
from pipeline import DecompNode


def _parse_json_fact(facts: str, key: str) -> dict[str, int]:
    match = re.search(rf"^{re.escape(key)}=(.+)$", facts, re.MULTILINE)
    assert match is not None, f"Missing {key} in facts:\n{facts}"
    return json.loads(match.group(1))


def _make_hand_made_log() -> str:
    # 7 distinct messages overall; 6 distinct among ERROR lines.
    lines = []
    # INFO messages (alpha=10 overall, 0 errors; beta=4 overall, 0 errors)
    for i in range(10):
        lines.append(f'2024-06-15T12:00:{i:02d}Z INFO status=200 msg="alpha ok"')
    for i in range(4):
        lines.append(f'2024-06-15T12:01:{i:02d}Z INFO status=200 msg="beta ok"')
    # ERROR messages: err1=7, err2=5, err3=3, err4=2, err5=2, err6=1
    for i in range(7):
        lines.append(f'2024-06-15T12:02:{i:02d}Z ERROR status=502 msg="err one"')
    for i in range(5):
        lines.append(f'2024-06-15T12:03:{i:02d}Z ERROR status=500 msg="err two"')
    for i in range(3):
        lines.append(f'2024-06-15T12:04:{i:02d}Z ERROR status=503 msg="err three"')
    for i in range(2):
        lines.append(f'2024-06-15T12:05:{i:02d}Z ERROR status=504 msg="err four"')
    for i in range(2):
        lines.append(f'2024-06-15T12:06:{i:02d}Z ERROR status=404 msg="err five"')
    lines.append('2024-06-15T12:07:00Z ERROR status=500 msg="err six"')
    return "\n".join(lines)


def _make_30_line_log() -> str:
    lines = []
    for i in range(1, 31):
        sev = "ERROR" if i % 3 == 0 else "INFO"
        status = "502" if sev == "ERROR" else "200"
        msg = "db timeout" if sev == "ERROR" else "request served"
        lines.append(
            f'2024-06-15T12:00:{i:02d}Z {sev} status={status} line={i:02d} msg="{msg}"'
        )
    return "\n".join(lines)


def test_count_facts_flag_off_unchanged(monkeypatch) -> None:
    monkeypatch.delenv("ROUGE_FIX_LEAF_FACTS", raising=False)
    facts = pipeline._count_facts(_make_hand_made_log())
    assert "payload_lines=34" in facts
    assert "top_messages_overall=" not in facts
    assert "top_error_messages=" not in facts


def test_count_facts_top5_messages_and_errors(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_LEAF_FACTS", "1")
    facts = pipeline._count_facts(_make_hand_made_log())
    assert "payload_lines=34" in facts

    top_overall = _parse_json_fact(facts, "top_messages_overall")
    assert len(top_overall) == 5
    assert list(top_overall.items()) == [
        ("alpha ok", 10),
        ("err one", 7),
        ("err two", 5),
        ("beta ok", 4),
        ("err three", 3),
    ]

    top_errors = _parse_json_fact(facts, "top_error_messages")
    assert len(top_errors) == 5
    # err five (2) and err four (2) tie; alphabetical tie-break puts err five before err four
    assert list(top_errors.items()) == [
        ("err one", 7),
        ("err two", 5),
        ("err three", 3),
        ("err five", 2),
        ("err four", 2),
    ]
    assert "err six" not in top_errors


def test_count_facts_msg_only_payload(monkeypatch) -> None:
    payload = 'msg="hello"\nmsg="hello"\nmsg="world"'
    monkeypatch.delenv("ROUGE_FIX_LEAF_FACTS", raising=False)
    assert pipeline._count_facts(payload) == ""

    monkeypatch.setenv("ROUGE_FIX_LEAF_FACTS", "1")
    facts = pipeline._count_facts(payload)
    assert _parse_json_fact(facts, "top_messages_overall") == {"hello": 2, "world": 1}
    assert "top_error_messages=" not in facts


def _node(node_id: str, text: str, task_type: str, payload: str) -> DecompNode:
    return DecompNode(
        node_id=node_id,
        text=text,
        intent_type="simple",
        token_length=100,
        depth=1,
        task_type=task_type,
        payload=payload,
    )


def test_leaf_prompt_counting_and_msg_freq_facts_only(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_LEAF_FACTS", "1")
    monkeypatch.setenv("ROUGE_COUNT_FACTS", "1")
    payload = _make_30_line_log()

    count_node = _node("root_n0", "Count the HTTP status codes.", "extraction", payload)
    count_prompt = pipeline._leaf_prompt(count_node, [])
    assert "Payload/context:" not in count_prompt
    assert "http_status_counts=" in count_prompt
    assert "payload_lines=30" in count_prompt
    assert "Summarize in at most four sentences." not in count_prompt

    msg_node = _node("root_n1", "List the most frequent error message.", "extraction", payload)
    msg_prompt = pipeline._leaf_prompt(msg_node, [])
    assert "Payload/context:" not in msg_prompt
    assert "top_error_messages=" in msg_prompt
    assert "Summarize in at most four sentences." not in msg_prompt


def test_leaf_prompt_summarize_and_extract_sliced_with_facts(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_LEAF_FACTS", "1")
    monkeypatch.setenv("ROUGE_COUNT_FACTS", "1")
    payload = _make_30_line_log()

    sum_node = _node("root_n2", "Summarize the incident.", "summarization", payload)
    sum_prompt = pipeline._leaf_prompt(sum_node, [])
    assert "Summarize in at most four sentences." in sum_prompt
    assert "Deterministic counts computed from the payload" in sum_prompt
    assert "line=01 " in sum_prompt
    assert "line=15 " in sum_prompt
    assert "line=16 " not in sum_prompt
    assert "line=25 " not in sum_prompt
    assert "line=26 " in sum_prompt
    assert "line=30 " in sum_prompt
    assert "... (10 lines omitted) ..." in sum_prompt

    ext_node = _node("root_n3", "Extract the affected components.", "extraction", payload)
    ext_prompt = pipeline._leaf_prompt(ext_node, [])
    assert "Summarize in at most four sentences." not in ext_prompt
    assert "Deterministic counts computed from the payload" in ext_prompt
    assert "line=15 " in ext_prompt
    assert "line=16 " not in ext_prompt
    assert "line=26 " in ext_prompt


def test_leaf_prompt_other_task_keeps_old_behavior(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_LEAF_FACTS", "1")
    monkeypatch.setenv("ROUGE_COUNT_FACTS", "1")
    monkeypatch.setenv("ROUGE_LEAF_SLICE_LINES", "0")
    payload = _make_30_line_log()

    code_node = _node("root_n4", "Write a regex to parse these lines.", "code_generation", payload)
    code_prompt = pipeline._leaf_prompt(code_node, [])
    assert "Payload/context:" in code_prompt
    assert "line=20 " in code_prompt
    assert "top_messages_overall=" not in code_prompt
    assert "Summarize in at most four sentences." not in code_prompt


def test_leaf_prompt_flag_off_keeps_full_payload_and_no_hint(monkeypatch) -> None:
    monkeypatch.delenv("ROUGE_FIX_LEAF_FACTS", raising=False)
    monkeypatch.setenv("ROUGE_COUNT_FACTS", "1")
    monkeypatch.setenv("ROUGE_LEAF_SLICE_LINES", "0")
    payload = _make_30_line_log()

    count_node = _node("root_n0", "Count the HTTP status codes.", "extraction", payload)
    count_prompt = pipeline._leaf_prompt(count_node, [])
    assert "Payload/context:" in count_prompt
    assert "top_error_messages=" not in count_prompt

    sum_node = _node("root_n2", "Summarize the incident.", "summarization", payload)
    sum_prompt = pipeline._leaf_prompt(sum_node, [])
    assert "Summarize in at most four sentences." not in sum_prompt

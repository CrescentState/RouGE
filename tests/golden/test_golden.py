"""Golden behavioral regression test (all flags OFF)."""
from __future__ import annotations

import difflib
import json
from pathlib import Path

from tests.golden.runner import run_all

EXPECTED_PATH = Path(__file__).resolve().parent / "expected.json"


def _diff_json(section: str, expected: dict, actual: dict) -> str:
    exp_lines = json.dumps(expected, indent=2, sort_keys=True).splitlines()
    act_lines = json.dumps(actual, indent=2, sort_keys=True).splitlines()
    diff = difflib.unified_diff(
        exp_lines,
        act_lines,
        fromfile=f"expected.json[{section}]",
        tofile=f"actual[{section}]",
        lineterm="",
    )
    return "\n".join(diff)


def test_golden_frozen_prompts_match_expected() -> None:
    expected = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
    actual = run_all(enforce_flags_off=True)
    for section in ("frozen", "expected_to_change"):
        if actual[section] != expected[section]:
            diff_text = _diff_json(section, expected[section], actual[section])
            raise AssertionError(f"Golden mismatch in '{section}':\n{diff_text}")

"""Golden behavioral regression tests (all flags OFF and all fix flags ON)."""
from __future__ import annotations

import difflib
import json
from pathlib import Path

from tests.golden.runner import run_all

GOLDEN_DIR = Path(__file__).resolve().parent
EXPECTED_PATH = GOLDEN_DIR / "expected.json"
EXPECTED_FLAGS_ON_PATH = GOLDEN_DIR / "expected_flags_on.json"

# Explicit allow-list of prompts expected to change when all fix flags are ON.
# Each entry names the single responsible flag and verified reason:
FLAGS_ON_ALLOW_LIST = {
    "bank_code_generation_01": "ROUGE_FIX_SHAPE_ROUTER: single-clause complex code prompt routes to INT8:shape_router (single_clause) instead of breakeven_direct",
    "bank_code_generation_02": "ROUGE_FIX_SHAPE_ROUTER: single-clause complex code prompt routes to INT8:shape_router (single_clause) instead of breakeven_direct",
    "bank_code_generation_03": "ROUGE_FIX_SHAPE_ROUTER: single-clause complex code prompt routes to INT8:shape_router (single_clause) instead of breakeven_direct",
    "bank_code_generation_04": "ROUGE_FIX_SHAPE_ROUTER: single-clause complex code prompt routes to INT8:shape_router (single_clause) instead of breakeven_direct",
    "bank_code_generation_05": "ROUGE_FIX_SHAPE_ROUTER: single-clause complex code prompt routes to INT8:shape_router (single_clause) instead of breakeven_direct",
    "bank_code_generation_06": "ROUGE_FIX_SHAPE_ROUTER: single-clause complex code prompt routes to INT8:shape_router (single_clause) instead of breakeven_direct",
    "eval_ext_001": "ROUGE_FIX_SHAPE_ROUTER: single-clause complex prompt routes to INT8:shape_router (single_clause) instead of breakeven_direct",
    "eval_code_001": "ROUGE_FIX_SHAPE_ROUTER: single-clause complex code prompt routes to INT8:shape_router (single_clause) instead of breakeven_direct",
    "eval_code_002": "ROUGE_FIX_SHAPE_ROUTER: single-clause complex code prompt routes to INT8:shape_router (single_clause) instead of breakeven_direct",
    "eval_seg_001": "ROUGE_FIX_SHAPE_ROUTER: single-clause complex prompt routes to INT8:shape_router (single_clause) instead of breakeven_direct",
    "gen_mixed_40L": "ROUGE_FIX_SEGMENTATION + ROUGE_FIX_SHAPE_ROUTER: strips 40-line ISO-Z log into payload while keeping 3 instructions, then shared_payload routes to 1 INT8:shape_router call",
    "gen_mixed_110L": "ROUGE_FIX_SEGMENTATION + ROUGE_FIX_SHAPE_ROUTER: strips 110-line ISO-Z log into payload while keeping 3 instructions, then shared_payload routes to 1 INT8:shape_router call",
    "SEG-1": "ROUGE_FIX_SEGMENTATION: masks the unlabeled 110-line ISO-Z log as payload (2 -> 1 clause, INT8 fallback -> INT4 leaf)",
    "SEG-2": "ROUGE_FIX_SEGMENTATION + ROUGE_FIX_SHAPE_ROUTER: merges non-task-verb sentences (10 -> 1 clause), then single_clause routes to INT8:shape_router",
    "SEG-3": "ROUGE_FIX_SEGMENTATION + ROUGE_FIX_SHAPE_ROUTER: avoids splitting on adjective 'next year' (2 -> 1 clause), then single_clause routes to INT8:shape_router",
}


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


def test_golden_flags_on(monkeypatch) -> None:
    for flag in (
        "ROUGE_FIX_SEGMENTATION",
        "ROUGE_FIX_TOKEN_GATE",
        "ROUGE_FIX_VRAM_COST",
        "ROUGE_FIX_CONCAT",
        "ROUGE_FIX_LEAF_FACTS",
        "ROUGE_FIX_DIRECT_PROMPT",
        "ROUGE_FIX_SHAPE_ROUTER",
        "ROUGE_FIX_LEAF_STOP",
    ):
        monkeypatch.setenv(flag, "1")
    monkeypatch.setenv("ROUGE_LEAF_SLICE_LINES", "15")

    expected_off = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
    expected_on = json.loads(EXPECTED_FLAGS_ON_PATH.read_text(encoding="utf-8"))
    actual = run_all(enforce_flags_off=False)

    # All non-allow-listed frozen prompts must still match expected.json identically
    frozen_unallowed_exp = {
        k: v for k, v in expected_off["frozen"].items() if k not in FLAGS_ON_ALLOW_LIST
    }
    frozen_unallowed_act = {
        k: v for k, v in actual["frozen"].items() if k not in FLAGS_ON_ALLOW_LIST
    }
    if frozen_unallowed_act != frozen_unallowed_exp:
        raise AssertionError(
            "Unexpected golden change with flags ON:\n"
            + _diff_json("frozen_non_allowlisted", frozen_unallowed_exp, frozen_unallowed_act)
        )

    # Allow-listed prompts must match expected_flags_on.json
    for section in ("frozen", "expected_to_change"):
        for pid, exp_val in expected_on[section].items():
            assert pid in FLAGS_ON_ALLOW_LIST
            assert actual[section][pid] == exp_val, (
                f"Flags-on mismatch for {pid} ({FLAGS_ON_ALLOW_LIST[pid]}):\n"
                + _diff_json(f"{section}:{pid}", exp_val, actual[section][pid])
            )

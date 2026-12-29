# Variant B Rule-Based Planner Summary (`test-planB-v1`)

- **Base:** `test-v4-1` (`fd86cda239e1656fbb4ee6e73c0cb3bf85cb98d8`, branch `test-v4-1-math-payload`)
- **Branch / Worktree:** `test-planB` in `C:\RouGE_test_planB`
- **Flags (all default OFF):** `ROUGE_PLAN_RULES`, `ROUGE_PLAN_VARIANT` (`a|b`), `ROUGE_JOIN_TEMPLATE`
- **Scope:** `DAG/rule_plan_b.py` (new), `tests/test_rule_plan_b.py` (new), `_rule_plan_hook` (28 lines) + 5 optional telemetry fields on `PipelineResult` in `pipeline.py`.

## Offline Plan Evaluation (`tests/plan_eval/plan_eval_set.json`, 26 prompts: 10 split, 16 single)

Saved to `C:\RouGE_test_planB\B_plan_eval_results.csv`.

| Metric | Result |
|---|---:|
| Decision accuracy | **100.0%** (`26/26`) |
| False-split rate (exp single, got split) | **0.0%** (`0/16`) |
| Missed-split rate (exp split, got single) | **0.0%** (`0/10`) |
| Clause-text match rate (normalised, split prompts) | **100.0%** (`23/23`) |
| Type accuracy (per clause) | **100.0%** (`23/23`) |
| Difficulty accuracy (per clause) | **100.0%** (`23/23`) |
| Route accuracy (per clause) | **100.0%** (`23/23`) |
| Dependency accuracy (raw vs `expected.deps`) | **73.1%** (`19/26` — see note) |
| Clause deciding signals | `lexicon`: 40, `inherited`: 1, `none`: 7 |
| Decision / clause / type / route mismatches | **0** |

> **Dependency accuracy note:** In `plan_eval_set.json`, all 16 `single` prompts have `expected.deps = []` even when `expected.reason = "dependent_clause"` (`mp09`, `mp10`, `mp11`, `mp14`, `mp15`, `mp21`, `mp22`). Variant B explicitly records `deps = [[later, earlier]]` on those 7 prompts per the Variant B spec, so all 7 raw `expected.deps` differences are intentional populated dependency edges rather than missed dependencies.

## Mismatch List
- Decision / clause / type / difficulty / route mismatches: **None (`0`)**.
- Raw `expected.deps` differences: `mp09`, `mp10`, `mp11`, `mp14`, `mp15`, `mp21`, `mp22` (all predicted `decision="single"`, `reason="dependent_clause"`, `deps=[[1, 0]]`, whereas `plan_eval_set.json` stores `deps=[]` for `single` items).

## Golden Suite & `test_fix_*.py` Results
- **All flags OFF:** **`48 passed, 1 skipped`** (`tests/golden/test_golden.py` + all 9 `tests/test_fix_*.py` + `tests/test_rule_plan_b.py`). Byte-identical to `test-v4-1`.
- **All flags ON (`ROUGE_PLAN_RULES=1`, `ROUGE_PLAN_VARIANT=b`, `ROUGE_JOIN_TEMPLATE=1`):** **`46 passed, 1 skipped, 2 failed`** — all `test_fix_*.py` and `test_rule_plan_b.py` passed; the only 2 diffs were in `test_golden.py` (which does not list `ROUGE_PLAN_RULES` in `runner.py`):
  - `eval_mix_001`: `root_n0`/`root_n1` → `rp_0`/`rp_1` (same `INT4:leaf+INT8:leaf`, 2 calls).
  - `eval_mix_003`: `root_n0` (`INT8`) + `root_n1` (`INT8`) → `rp_0` (`INT4`) + `rp_1` (`INT8`) (2 calls, extraction clause routed to `INT4`).

## Uncertainties / Risks
- Rules were evaluated on the 26-prompt labelled set (`plan_eval_set.json`) and should still be validated on live unseen prompts.
- End-to-end live generation on 3 split prompts awaits server start from `C:\RouGE_test_planB\Setup`.

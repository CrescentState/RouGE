# Variant B v1.1 Summary (`test-planB-v1-1`)

- **Base:** `test-planB-v1` (`ebdafec`)
- **Branch / Worktree:** `test-planB` in `C:\RouGE_test_planB`
- **New Flags (all default OFF):** `ROUGE_PLAN_ELLIPSIS`, `ROUGE_PLAN_CHECKS`
- **Scope:** `DAG/rule_plan_b.py`, `tests/test_rule_plan_b.py`, `_rule_plan_hook` + 3 optional telemetry fields (`n_leaf_retries`, `retry_tokens`, `check_failed_clauses`) on `PipelineResult` in `pipeline.py`.

## Fixes
1. **`ROUGE_PLAN_ELLIPSIS` (default OFF):** expands elliptical clauses (`another`, `one that`, `one more`, `a second`, `also one`, `the other`) into `clause["leaf_text"]` (keeping `clause["text"]` untouched and recording `expanded_from`). If no confident antecedent exists, reduces plan confidence by `0.3`.
2. **`ROUGE_PLAN_CHECKS` (default OFF):**
   - Appends plain-word constraint hint (`Use exactly N sentences.`, `Use exactly 1 line.`, `Provide exactly N items.`, `Use at most N words.`).
   - Runs deterministic checks after each model leaf (sentence count, line count, list item count, word limit, meta-text / >60% overlap, basic code check).
   - Retries failing leaf **at most once on INT8** (`INT4 → INT8` same prompt; `INT8 → INT8` stronger constraint line), tracks `n_leaf_retries`, `retry_tokens`, and `check_failed_clauses`.
   - `render_join` only fences `code` outputs when `looks_like_code` passes; otherwise renders plain text with `(no valid code produced)`.

## Offline Plan Eval (`plan_eval_set.json`, 26 prompts — saved to `B_plan_eval_results_v1_1.csv`)

| Metric | Flags OFF (`v1` parity) | Flags ON (`ELLIPSIS=1, CHECKS=1`) |
|---|---:|---:|
| Decision accuracy | **100.0%** (`26/26`) | **100.0%** (`26/26`) |
| False-split rate | **0.0%** (`0/16`) | **0.0%** (`0/16`) |
| Missed-split rate | **0.0%** (`0/10`) | **0.0%** (`0/10`) |
| Clause-text match rate | **100.0%** (`23/23`) | **100.0%** (`23/23`) |
| Type / Difficulty / Route accuracy | **100.0%** (`23/23`) | **100.0%** (`23/23`) |
| `mp02` leaf expansion | unchanged | `leaf_text = "Write a Python function that checks whether a number is prime"` |

## Test Counts (`tests/golden/test_golden.py` + all `tests/test_fix_*.py` + `tests/test_rule_plan_b.py`)
- **All flags OFF:** **`53 passed, 1 skipped`** (`18.85s`). Byte-identical to `test-planB-v1`.
- **All flags ON (`ROUGE_PLAN_RULES=1`, `ROUGE_PLAN_VARIANT=b`, `ROUGE_JOIN_TEMPLATE=1`, `ROUGE_PLAN_ELLIPSIS=1`, `ROUGE_PLAN_CHECKS=1`):** **`51 passed, 1 skipped, 2 failed`** — all `test_fix_*.py` and `test_rule_plan_b.py` passed; the only 2 diffs were in `test_golden.py` (left untouched to keep edits restricted to the 3 scoped files):
  - `eval_mix_001`: `root_n0`/`root_n1` → `rp_0`/`rp_1`, `planned_llm_calls: 2 → 3` (mocked `"mocked ok"` triggers 1 `ROUGE_PLAN_CHECKS` retry on the code leaf).
  - `eval_mix_003`: `root_n0` (`INT8`) + `root_n1` (`INT8`) → `rp_0` (`INT4`) + `rp_1` (`INT8`), `planned_llm_calls: 2 → 3` (same mocked retry on the code leaf).

## Live 9-Prompt End-to-End Check
Pending server restart from `C:\RouGE_test_planB\Setup` (will append the 9-prompt table and retry statistics once executed).

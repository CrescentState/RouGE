"""Golden suite runner: frozen prompt set and deterministic mocked execution."""
from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import requests

import DAG.decompose as decomp_mod  # noqa: F401
import pipeline as pipe_mod
from DAG.decompose import get_llm_call_stats, reset_llm_call_count
from gen_test_prompts import log_lines, mixed_prompt

FEATURE_FLAGS = (
    "ROUGE_FIX_TOKEN_GATE",
    "ROUGE_FIX_SEGMENTATION",
    "ROUGE_FIX_VRAM_COST",
    "ROUGE_FIX_CONCAT",
    "ROUGE_LEAF_SLICE_LINES",
    "ROUGE_FIX_BENCH_ORDER",
    "ROUGE_FIX_BENCH_PROMPT",
    "ROUGE_FIX_LEAF_FACTS",
    "ROUGE_FIX_DIRECT_PROMPT",
    "ROUGE_FIX_SHAPE_ROUTER",
    "ROUGE_FIX_LEAF_STOP",
    "ROUGE_FIX_MATH_FACTS",
    "ROUGE_FIX_PAYLOAD_SINGLE",
    "ROUGE_FIX_DIRECT_PROMPT_CLEAN",
    "ROUGE_DIRECT_PROMPT_STYLE",
)


def build_prompt_suite() -> tuple[dict[str, str], dict[str, str]]:
    """Return (frozen_prompts, expected_to_change_prompts) (>= 40 total)."""
    bank = json.loads(
        (ROOT / "classifier" / "bank" / "prototype_bank.json").read_text(encoding="utf-8")
    )
    eval_rows = [
        json.loads(line)
        for line in (ROOT / "classifier" / "data" / "evaluation.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    frozen: dict[str, str] = {}
    # 24 representative bank prompts (6 per category)
    for cat in ("summarization", "extraction", "code_generation", "creative_writing"):
        for idx, text in enumerate(bank[cat][:6], start=1):
            frozen[f"bank_{cat}_{idx:02d}"] = text

    # 13 representative evaluation.jsonl prompts across all groups
    by_group: dict[str, list[dict]] = {}
    for row in eval_rows:
        by_group.setdefault(row["group"], []).append(row)
    for grp, count in (
        ("summarization", 2),
        ("extraction", 2),
        ("code_generation", 2),
        ("creative_writing", 2),
        ("mixed_intent", 3),
        ("unknown", 1),
        ("segmentation", 1),
    ):
        for row in by_group[grp][:count]:
            frozen[f"eval_{row['id']}"] = row["prompt"]

    # 6 generated test prompts at --lines 40 and --lines 110 (3 variants each)
    for n in (40, 110):
        frozen[f"gen_mixed_{n}L"] = mixed_prompt(n)
        frozen[f"gen_log_marker_{n}L"] = f"Summarize this server log.\nLOG:\n{log_lines(n)}"
        frozen[f"gen_fenced_{n}L"] = f"Summarize this server log.\n```\n{log_lines(n)}\n```"

    # 3 failing segmentation cases expected to change when ROUGE_FIX_SEGMENTATION=1
    expected_to_change: dict[str, str] = {
        "SEG-1": f"Summarize this server log.\n{log_lines(110)}",
        "SEG-2": (
            "Summarize the quarterly engineering report for executive leadership. "
            "Focus on the major reliability milestones achieved during Q3. "
            "Highlight any incidents that caused customer-facing downtime. "
            "Include the root causes identified during postmortems. "
            "Keep the tone neutral and factual throughout. "
            "Avoid mentioning internal team names or individual contributors. "
            "Limit the entire summary to three short paragraphs. "
            "Use plain language suitable for non-technical stakeholders. "
            "Emphasize concrete metrics such as latency and uptime percentages. "
            "Do not include speculative future roadmap items."
        ),
        "SEG-3": "Explain the research and development budget for next year.",
    }
    return frozen, expected_to_change


PIPELINE_DEFAULTS = (
    "ROUGE_BREAKEVEN",
    "ROUGE_DETERMINISTIC_DAG",
    "ROUGE_SKIP_SYNTHESIS",
    "ROUGE_LEAF_TOKEN_CAPS",
    "ROUGE_CHUNK_REDUCE",
)


@contextmanager
def clean_pipeline_globals():
    """Reset non-fix pipeline switches and ENERGY_MODEL to defaults."""
    prev = {k: os.environ.get(k) for k in PIPELINE_DEFAULTS}
    prev_energy = pipe_mod.ENERGY_MODEL
    for k in PIPELINE_DEFAULTS:
        os.environ.pop(k, None)
    pipe_mod.set_energy_cost_model(pipe_mod.EnergyCostModel())
    try:
        yield
    finally:
        pipe_mod.set_energy_cost_model(prev_energy)
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextmanager
def all_flags_off():
    """Ensure all ROUGE_FIX_* flags are OFF and pipeline globals are at defaults."""
    prev = {k: os.environ.get(k) for k in FEATURE_FLAGS}
    for k in FEATURE_FLAGS:
        os.environ.pop(k, None)
    with clean_pipeline_globals():
        try:
            yield
        finally:
            for k, v in prev.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


@contextmanager
def mocked_llm_http():
    """Deterministic CPU-only mock for /telemetry, /token-count, and /generate."""
    orig_get = requests.get
    orig_post = requests.post

    def _mock_get(url: str, *args, **kwargs):
        class _Resp:
            status_code = 200
            def raise_for_status(self): pass
            def json(self):
                return {"free_vram_mb": 6000.0, "total_vram_mb": 8192.0}
        return _Resp()

    def _mock_post(url: str, json: dict | None = None, *args, **kwargs):
        payload = json or {}
        if url.endswith("/token-count"):
            text = payload.get("system_prompt", "") + "\n" + payload.get("prompt", "")
            n = max(1, len(text) // 4)
            margin = int(payload.get("safety_margin_tokens", 64))
            res_tok = int(payload.get("reserved_output_tokens", 256))
            avail = max(0, 8192 - n - margin)
            data = {
                "input_tokens": n,
                "context_size": 8192,
                "safety_margin_tokens": margin,
                "available_output_tokens": avail,
                "reserved_output_tokens": res_tok,
                "fits": avail >= res_tok,
            }
        else:
            bm = payload.get("baseline_mode", "")
            is_planner = bm == "VRAM-gated" or "grammar" in payload
            if is_planner:
                resp_text = (
                    '{"nodes": ['
                    '{"node_id": "t1", "text": "Execute part 1", "intent_type": "simple", "token_length": 4, "atomic": true},'
                    '{"node_id": "t2", "text": "Execute part 2", "intent_type": "complex", "token_length": 4, "atomic": true}'
                    '], "edges": [{"from": "t1", "to": "t2"}]}'
                )
            else:
                resp_text = "Mock deterministic response."
            in_tok = max(1, len(payload.get("prompt", "")) // 4)
            out_tok = max(1, len(resp_text) // 4)
            data = {
                "response": resp_text,
                "input_tokens": in_tok,
                "generated_tokens": out_tok,
                "max_tokens_used": int(payload.get("max_tokens", 256)),
                "context_size": 8192,
                "timings": {},
            }

        class _Resp:
            status_code = 200
            def raise_for_status(self): pass
            def json(self): return data

        return _Resp()

    requests.get = _mock_get
    requests.post = _mock_post
    try:
        yield
    finally:
        requests.get = orig_get
        requests.post = orig_post


def evaluate_prompt(prompt_id: str, prompt: str) -> dict:
    """Run one prompt through the deterministic pipeline and capture its signature."""
    reset_llm_call_count()
    res = pipe_mod.run_pipeline(prompt, pipeline_id=f"golden_{prompt_id}")
    stats = get_llm_call_stats()
    return {
        "clauses": [c.text for c in res.classification.clauses],
        "task_types": [c.task_type for c in res.classification.clauses],
        "aggregate_label": res.classification.aggregate_label,
        "route": "+".join(f"{t.engine}:{t.resolved_via}" for t in res.task_results),
        "dag_shape": [
            [t.node_id, t.engine, t.resolved_via] for t in res.task_results
        ],
        "planned_llm_calls": sum(v[0] for v in stats.values()),
    }


def run_all(*, enforce_flags_off: bool = True) -> dict:
    frozen, expected_to_change = build_prompt_suite()
    ctx = all_flags_off() if enforce_flags_off else _noop_ctx()
    with ctx, mocked_llm_http():
        return {
            "frozen": {pid: evaluate_prompt(pid, p) for pid, p in frozen.items()},
            "expected_to_change": {
                pid: evaluate_prompt(pid, p) for pid, p in expected_to_change.items()
            },
        }


@contextmanager
def _noop_ctx():
    with clean_pipeline_globals():
        yield

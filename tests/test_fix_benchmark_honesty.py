"""Tests for F6 (fix/benchmark-honesty)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

import benchmark
import benchmark_protocol
from DAG.decompose import GenerationResult

ROOT = Path(__file__).resolve().parents[1]

FROZEN_22_COLS = [
    "run_id",
    "timestamp",
    "prompt_hash",
    "mode",
    "success",
    "duration_seconds",
    "sample_count",
    "energy_joules",
    "average_power_w",
    "peak_power_w",
    "average_used_vram_mb",
    "peak_used_vram_mb",
    "minimum_free_vram_mb",
    "peak_temperature_c",
    "average_gpu_util_pct",
    "peak_gpu_util_pct",
    "input_tokens",
    "output_tokens",
    "task_count",
    "synthesis_rounds",
    "warning_count",
    "error",
]
NEW_COLS = [
    "pass_flag",
    "raw_success",
    "route",
    "call_count",
    "tokens_per_node",
    "synthesis_flag",
    "fallback_flag",
    "energy_source",
]


def test_run_fields_additive_only() -> None:
    assert benchmark.RUN_FIELDS[:22] == FROZEN_22_COLS
    for col in NEW_COLS:
        assert col in benchmark.RUN_FIELDS


def test_truncated_answer_gets_pass_flag_false(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(benchmark, "RUNS_CSV", tmp_path / "runs.csv")
    monkeypatch.setattr(benchmark, "SAMPLES_CSV", tmp_path / "samples.csv")
    monkeypatch.setattr(benchmark, "ANSWERS_JSONL", tmp_path / "answers.jsonl")

    class _DummySampler:
        error = ""
        samples: list = []
        def start(self): pass
        def stop(self, dt): return benchmark.RunMetrics(duration_seconds=dt, sample_count=0, energy_source="nvml")

    monkeypatch.setattr(
        benchmark,
        "generate_int8",
        lambda *a, **kw: GenerationResult(
            response="Summary of the log.",
            input_tokens=50,
            generated_tokens=1024,
            max_tokens_used=1024,
        ),
    )
    out = benchmark.run_benchmark(
        "Summarize the log.",
        "normal",
        persist=True,
        sampler_factory=_DummySampler,
        expected_clauses=["Summarize the log."],
    )
    assert out.success is True
    assert out.truncated is True
    assert out.pass_flag is False

    rows = list(csv.DictReader((tmp_path / "runs.csv").open(encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["pass_flag"] == "False"
    assert rows[0]["raw_success"] == "True"
    assert rows[0]["route"] == "INT8:normal"
    ans_lines = (tmp_path / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ans_lines) == 1
    assert json.loads(ans_lines[0])["answer"] == "Summary of the log."


def test_bench_order_and_prompt_flags(monkeypatch) -> None:
    seen: list[tuple[str, str]] = []

    def _fake_run(prompt, mode, **kwargs):
        seen.append((mode, kwargs.get("system_prompt", "")))
        return benchmark.BenchmarkOutcome(
            run_id="r",
            mode=mode,
            prompt_hash="h",
            started_at=0.0,
            success=True,
            metrics=benchmark.RunMetrics(duration_seconds=0.1, sample_count=0),
            answer="Summary.",
        )

    monkeypatch.setattr(benchmark_protocol, "run_benchmark", _fake_run)
    monkeypatch.setattr(benchmark_protocol, "prompt_clauses", lambda p: ["Summarize"])
    monkeypatch.setattr(benchmark_protocol, "measure_idle_baseline", lambda s: benchmark.IdleBaseline(seconds=0.0))

    # Flags OFF: always normal then middleware
    monkeypatch.delenv("ROUGE_FIX_BENCH_ORDER", raising=False)
    monkeypatch.delenv("ROUGE_FIX_BENCH_PROMPT", raising=False)
    seen.clear()
    benchmark_protocol.run_protocol("Summarize.", repeats=5, warmup=1, idle_seconds=0.0)
    measured_off = [m for m, _ in seen[2:]]
    assert measured_off == ["normal", "middleware"] * 5

    # Flags ON: alternating order + explicit DIRECT_SYSTEM_PROMPT
    monkeypatch.setenv("ROUGE_FIX_BENCH_ORDER", "1")
    monkeypatch.setenv("ROUGE_FIX_BENCH_PROMPT", "1")
    seen.clear()
    benchmark_protocol.run_protocol("Summarize.", repeats=5, warmup=1, idle_seconds=0.0)
    measured_on = seen[2:]
    assert [m for m, _ in measured_on[:4]] == ["normal", "middleware", "middleware", "normal"]
    assert all(sp == benchmark.DIRECT_SYSTEM_PROMPT for _, sp in measured_on)


def test_check_log_ground_truth(tmp_path) -> None:
    gt = tmp_path / "ground_truth.json"
    gt.write_text(json.dumps({"E1001": 4, "E2040": 5, "E3007": 10, "E5030": 1}), encoding="utf-8")
    good = "Counts: E1001: 4, E2040: 5, E3007: 10, E5030: 1."
    bad = "Counts: E1001: 4, E2040: 3, E3007: 10, E5030: 1."
    assert benchmark.check_log_ground_truth(good, gt)["exact_match"] is True
    res_bad = benchmark.check_log_ground_truth(bad, gt)
    assert res_bad["exact_match"] is False
    assert res_bad["missing"] == ["E2040"]


def test_score_mixed_answer_exact_counts_and_failures() -> None:
    prompt = (
        "Analyze this log:\n"
        '2024-06-15T13:00:00Z INFO status=200 path=/api/orders user=1 msg="ok"\n'
        '2024-06-15T13:01:01Z ERROR status=502 path=/checkout user=2 msg="gateway returned bad response"\n'
        '2024-06-15T13:02:02Z ERROR status=502 path=/api/orders user=3 msg="gateway returned bad response"\n'
        '2024-06-15T13:03:03Z ERROR status=500 path=/search user=4 msg="database pool exhausted"\n\n'
        "Count the HTTP status codes, list the most frequent error message, and summarize the incident."
    )
    good_answer = (
        "HTTP status code counts: 200: 1, 500: 1, 502: 2.\n"
        "Most frequent error message: gateway returned bad response.\n\n"
        "During the incident window the checkout and orders endpoints experienced repeated "
        "gateway failures alongside a single database pool exhaustion error while normal "
        "traffic succeeded once."
    )
    res_good = benchmark.score_mixed_answer(good_answer, prompt)
    assert res_good["status_counts_ok"] is True
    assert res_good["top_error_message_ok"] is True
    assert res_good["summary_paragraph_ok"] is True
    assert res_good["all_ok"] is True

    wrong_answer = "200: 1, 500: 1, 502: 9. Most frequent: database pool exhausted. Short."
    res_bad = benchmark.score_mixed_answer(wrong_answer, prompt)
    assert res_bad["status_counts_ok"] is False
    assert res_bad["top_error_message_ok"] is False
    assert res_bad["summary_paragraph_ok"] is False
    assert res_bad["all_ok"] is False


def test_rescore_existing_middleware_experiments() -> None:
    me_path = ROOT / "evaluation" / "middleware_experiments.csv"
    if not me_path.exists():
        pytest.skip(f"{me_path} is not present in this checkout")
    with me_path.open(encoding="utf-8") as f:
        measured = [r for r in csv.DictReader(f) if r.get("warmup") != "True"]
    norm = [r for r in measured if r["condition"] == "normal"]
    mw = [r for r in measured if r["condition"] == "middleware_concat"]
    norm_pass = sum(1 for r in norm if r["pass_flag"] == "True") / len(norm)
    mw_pass = sum(1 for r in mw if r["pass_flag"] == "True") / len(mw)
    assert round(norm_pass * 100, 1) == 11.1
    assert round(mw_pass * 100, 1) == 95.6

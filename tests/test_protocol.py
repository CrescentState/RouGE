from __future__ import annotations

import os

import benchmark
import benchmark_protocol


def _outcome(
    mode: str,
    duration: float,
    *,
    energy: float = 100.0,
    answer: str = "deliverable one",
    success: bool = True,
    truncated: bool = False,
    calls: int = 1,
) -> benchmark.BenchmarkOutcome:
    metrics = benchmark.RunMetrics(
        duration_seconds=duration,
        sample_count=1,
        energy_joules=energy,
        gpu_energy_joules=energy,
        average_gpu_util_pct=50.0,
        peak_used_vram_mb=1000.0,
    )
    return benchmark.BenchmarkOutcome(
        run_id=f"{mode}-{duration}",
        mode=mode,
        prompt_hash="hash",
        started_at=0.0,
        success=success,
        metrics=metrics,
        answer=answer,
        truncated=truncated,
        llm_calls=calls,
    )


def test_net_energy_subtracts_idle_and_clamps():
    assert benchmark.net_energy_joules(100.0, 2.0, 10.0) == 80.0
    assert benchmark.net_energy_joules(10.0, 2.0, 10.0) == 0.0
    assert benchmark.net_energy_joules(None, 2.0, 10.0) is None
    assert benchmark.net_energy_joules(100.0, None, 10.0) == 100.0


def test_check_completeness_flags_missing_clause():
    complete = benchmark_protocol.check_completeness(
        "Here are the emails and the validator code.",
        ["extract the emails", "write the validator"],
    )
    assert complete.complete

    partial = benchmark_protocol.check_completeness(
        "Here are the emails.",
        ["extract the emails", "write the validator"],
    )
    assert not partial.complete
    assert partial.missing == ("write the validator",)


def test_pass_flag_requires_complete_untruncated_answer():
    clauses = ["deliverable one"]
    good = benchmark_protocol._protocol_run(
        _outcome("normal", 1.0),
        clauses=clauses,
        idle_baseline=None,
        repeat_index=0,
        warmup=False,
    )
    assert good.pass_flag

    truncated = benchmark_protocol._protocol_run(
        _outcome("normal", 1.0, truncated=True),
        clauses=clauses,
        idle_baseline=None,
        repeat_index=0,
        warmup=False,
    )
    assert not truncated.pass_flag

    missing = benchmark_protocol._protocol_run(
        _outcome("normal", 1.0, answer="nothing relevant"),
        clauses=clauses,
        idle_baseline=None,
        repeat_index=0,
        warmup=False,
    )
    assert not missing.pass_flag


def test_run_protocol_warmup_repeats_medians_and_env(monkeypatch):
    normal = iter([1.0, 10.0, 12.0, 14.0, 16.0, 18.0])
    middleware = iter([2.0, 20.0, 22.0, 24.0, 26.0, 28.0])
    seen_sampling: list[tuple[str | None, str | None]] = []

    def fake_run(prompt, mode, **kwargs):
        seen_sampling.append(
            (os.environ.get("ROUGE_TEMPERATURE"), os.environ.get("ROUGE_SEED"))
        )
        duration = next(normal if mode == "normal" else middleware)
        return _outcome(mode, duration)

    monkeypatch.setattr(benchmark_protocol, "run_benchmark", fake_run)
    monkeypatch.setattr(
        benchmark_protocol, "prompt_clauses", lambda prompt: ["deliverable one"]
    )
    monkeypatch.setenv("ROUGE_TEMPERATURE", "0.8")
    monkeypatch.delenv("ROUGE_SEED", raising=False)
    idle = benchmark.IdleBaseline(
        seconds=30.0, gpu_power_w=2.0, cpu_power_w=1.0
    )

    result = benchmark_protocol.run_protocol(
        "prompt",
        repeats=5,
        warmup=1,
        idle_baseline=idle,
        persist=False,
    )

    assert len(result.runs) == (1 + 5) * 2
    assert result.summaries["normal"].warmups == 1
    assert result.summaries["middleware"].warmups == 1
    assert result.summaries["normal"].repeats == 5
    assert result.summaries["normal"].medians["duration_seconds"] == 14.0
    assert result.summaries["middleware"].medians["duration_seconds"] == 24.0
    # Median normal run: 100 J - 2 W * 14 s.
    assert result.summaries["normal"].medians["net_gpu_energy_joules"] == 72.0
    assert all(sample == ("0.0", "0") for sample in seen_sampling)
    # The pinned values are removed afterwards; the pre-existing one returns.
    assert os.environ.get("ROUGE_TEMPERATURE") == "0.8"
    assert "ROUGE_SEED" not in os.environ


def test_idle_baseline_uses_counter_delta(monkeypatch):
    values = iter([1000.0, 61_000.0])
    monkeypatch.setattr(benchmark.pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(
        benchmark.pynvml, "nvmlDeviceGetHandleByIndex", lambda index: object()
    )
    monkeypatch.setattr(
        benchmark, "gpu_energy_millijoules", lambda handle: next(values)
    )
    monkeypatch.setattr(benchmark, "cpu_package_energy_microjoules", lambda: None)

    baseline = benchmark.measure_idle_baseline(
        seconds=30.0, sleep=lambda seconds: None
    )

    assert baseline.gpu_energy_joules == 60.0
    assert baseline.gpu_power_w == 2.0
    assert baseline.cpu_power_w is None


def test_protocol_persists_run_and_summary_rows(monkeypatch, tmp_path):
    runs_csv = tmp_path / "protocol_runs.csv"
    summary_csv = tmp_path / "protocol_summary.csv"
    monkeypatch.setattr(benchmark_protocol, "PROTOCOL_RUNS_CSV", runs_csv)
    monkeypatch.setattr(benchmark_protocol, "PROTOCOL_SUMMARY_CSV", summary_csv)
    monkeypatch.setattr(
        benchmark_protocol,
        "run_benchmark",
        lambda prompt, mode, **kwargs: _outcome(mode, 2.0),
    )
    monkeypatch.setattr(
        benchmark_protocol, "prompt_clauses", lambda prompt: ["deliverable one"]
    )

    benchmark_protocol.run_protocol(
        "prompt",
        repeats=5,
        warmup=1,
        idle_baseline=benchmark.IdleBaseline(seconds=30.0, gpu_power_w=1.0),
    )

    run_lines = runs_csv.read_text().splitlines()
    summary_lines = summary_csv.read_text().splitlines()
    # header + (1 warm-up + 5 repeats) * 2 modes
    assert len(run_lines) == 13
    # header + one summary per mode
    assert len(summary_lines) == 3
    assert "pass_flag" in run_lines[0]
    assert "median_gpu_energy_joules" in summary_lines[0]


def test_protocol_rejects_short_series():
    try:
        benchmark_protocol.run_protocol(
            "prompt",
            repeats=4,
            idle_baseline=benchmark.IdleBaseline(seconds=1.0),
            persist=False,
        )
    except ValueError as exc:
        assert "5" in str(exc)
    else:
        raise AssertionError("fewer than 5 repeats must be rejected")


def test_sampler_prefers_cumulative_energy_counter(monkeypatch):
    sampler = benchmark.TelemetrySampler()
    sampler.samples = [
        benchmark.TelemetrySample(0.0, 1000, 7000, 10, 45, 20),
        benchmark.TelemetrySample(1.0, 1000, 7000, 10, 45, 20),
    ]
    sampler._gpu_energy_start_mj = 1000.0
    sampler._cpu_energy_start_uj = 1_000_000.0
    monkeypatch.setattr(benchmark, "gpu_energy_millijoules", lambda handle: 3000.0)
    monkeypatch.setattr(
        benchmark, "cpu_package_energy_microjoules", lambda: 3_000_000.0
    )

    metrics = sampler.stop(2.0)

    assert metrics.gpu_energy_joules == 2.0
    assert metrics.cpu_energy_joules == 2.0
    assert metrics.energy_joules == 2.0
    assert metrics.integrated_energy_joules == 10.0
    assert metrics.energy_source == "nvml_counter"


def test_sampler_falls_back_when_counter_unsupported(monkeypatch):
    sampler = benchmark.TelemetrySampler()
    sampler.samples = [
        benchmark.TelemetrySample(0.0, 1000, 7000, 10, 45, 20),
        benchmark.TelemetrySample(1.0, 1000, 7000, 10, 45, 20),
    ]
    sampler._gpu_energy_start_mj = 1000.0
    monkeypatch.setattr(benchmark, "gpu_energy_millijoules", lambda handle: None)
    monkeypatch.setattr(
        benchmark, "cpu_package_energy_microjoules", lambda: None
    )

    metrics = sampler.stop(2.0)

    assert metrics.gpu_energy_joules is None
    assert metrics.energy_joules == 10.0
    assert metrics.energy_source == "power_integration"


def test_s0_pure_helpers():
    import s0_foundation as s0

    assert s0.linear_slope([1, 2, 3], [2, 4, 6]) == 2.0
    assert s0.linear_slope([1, None], [2, 4]) is None
    assert s0.linear_slope([1], [2]) is None
    assert s0.coefficient_of_variation([10, 10, 10]) == 0.0
    assert s0.coefficient_of_variation([10]) is None
    assert s0.median_or_none([1, None, 3]) == 2.0
    assert s0.median_or_none([None]) is None


def test_generate_counts_llm_calls_and_pins_sampling(monkeypatch):
    import importlib

    decompose = importlib.import_module("DAG.decompose")

    payloads = []

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": "ok", "input_tokens": 1, "generated_tokens": 2}

    def fake_post(url, json=None, timeout=None):
        payloads.append(json)
        return FakeResponse()

    monkeypatch.setattr(decompose.requests, "post", fake_post)
    decompose.reset_llm_call_count()

    decompose.generate_int8("hi", temperature=0.0, seed=7, min_tokens=5)

    assert decompose.get_llm_call_count() == 1
    assert decompose.get_llm_token_counts() == (1, 2)
    assert payloads[0]["temperature"] == 0.0
    assert payloads[0]["seed"] == 7
    assert payloads[0]["min_tokens"] == 5

    monkeypatch.setenv("ROUGE_TEMPERATURE", "0.0")
    monkeypatch.setenv("ROUGE_SEED", "3")
    decompose.generate_int8("hi")

    assert decompose.get_llm_call_count() == 2
    assert payloads[1]["temperature"] == 0.0
    assert payloads[1]["seed"] == 3
    assert "min_tokens" not in payloads[1]

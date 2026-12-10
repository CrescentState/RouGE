from __future__ import annotations

from types import SimpleNamespace

import benchmark
from DAG.decompose import GenerationResult


class FakeSampler:
    instances = []

    def __init__(self):
        self.samples = [
            benchmark.TelemetrySample(0.0, 1000, 7000, 10, 45, 20),
            benchmark.TelemetrySample(1.0, 1200, 6800, 20, 47, 60),
            benchmark.TelemetrySample(2.0, 1100, 6900, 10, 46, 30),
        ]
        self.error = ""
        self.started = False
        self.stopped = False
        self.__class__.instances.append(self)

    def start(self):
        self.started = True

    def stop(self, duration_seconds):
        self.stopped = True
        return benchmark.aggregate_metrics(self.samples, duration_seconds)


def test_aggregate_metrics_integrates_energy():
    metrics = benchmark.aggregate_metrics(
        [
            benchmark.TelemetrySample(0.0, 1000, 7000, 10, 45, 20),
            benchmark.TelemetrySample(1.0, 1200, 6800, 20, 47, 60),
            benchmark.TelemetrySample(2.0, 1100, 6900, 10, 46, 30),
        ],
        duration_seconds=2.0,
    )

    assert metrics.energy_joules == 30.0
    assert metrics.average_power_w == 40 / 3
    assert metrics.peak_used_vram_mb == 1200
    assert metrics.minimum_free_vram_mb == 6800
    assert metrics.peak_temperature_c == 47
    assert metrics.peak_gpu_util_pct == 60


def test_normal_mode_is_one_direct_int8_call(monkeypatch):
    calls = []

    def fake_generate(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return GenerationResult(
            response="direct answer",
            input_tokens=12,
            generated_tokens=25,
        )

    monkeypatch.setattr(benchmark, "generate_int8", fake_generate)
    monkeypatch.setattr(
        benchmark,
        "run_pipeline",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("normal mode must not invoke the middleware")
        ),
    )

    outcome = benchmark.run_benchmark(
        "test prompt",
        "normal",
        run_id="normal-run",
        persist=False,
        sampler_factory=FakeSampler,
    )

    assert outcome.success
    assert outcome.answer == "direct answer"
    assert outcome.task_count == 1
    assert outcome.input_tokens == 12
    assert outcome.output_tokens == 25
    assert len(calls) == 1
    assert calls[0][1]["baseline_mode"] == "normal:int8"
    assert calls[0][1]["max_tokens"] == 1024


def test_middleware_mode_uses_pipeline(monkeypatch):
    result = SimpleNamespace(
        final_answer="middleware answer",
        warnings=["test warning"],
        task_results=[
            SimpleNamespace(input_tokens=10, generated_tokens=20),
            SimpleNamespace(input_tokens=11, generated_tokens=21),
        ],
        synthesis_rounds=1,
        final_generation=GenerationResult(
            response="middleware answer", input_tokens=30, generated_tokens=40
        ),
    )
    monkeypatch.setattr(benchmark, "run_pipeline", lambda *args, **kwargs: result)
    monkeypatch.setattr(
        benchmark,
        "generate_int8",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("middleware mode must not use direct execution")
        ),
    )

    outcome = benchmark.run_benchmark(
        "test prompt",
        "middleware",
        run_id="middleware-run",
        persist=False,
        sampler_factory=FakeSampler,
    )

    assert outcome.success
    assert outcome.answer == "middleware answer"
    assert outcome.task_count == 2
    assert outcome.synthesis_rounds == 1
    assert outcome.input_tokens == 51
    assert outcome.output_tokens == 81
    assert outcome.warnings == ["test warning"]


def test_sampler_stops_and_failure_is_returned(monkeypatch):
    FakeSampler.instances.clear()
    monkeypatch.setattr(
        benchmark,
        "generate_int8",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("engine down")),
    )

    outcome = benchmark.run_benchmark(
        "test prompt",
        "normal",
        persist=False,
        sampler_factory=FakeSampler,
    )

    assert not outcome.success
    assert outcome.error == "engine down"
    assert FakeSampler.instances[-1].started
    assert FakeSampler.instances[-1].stopped


def test_history_matches_latest_opposite_mode(monkeypatch, tmp_path):
    runs_path = tmp_path / "benchmark_runs.csv"
    samples_path = tmp_path / "benchmark_samples.csv"
    monkeypatch.setattr(benchmark, "RUNS_CSV", runs_path)
    monkeypatch.setattr(benchmark, "SAMPLES_CSV", samples_path)
    prompt_hash = benchmark.prompt_fingerprint("same prompt")
    metrics = benchmark.RunMetrics(duration_seconds=1.0, sample_count=1)
    sample = benchmark.TelemetrySample(0.0, 1000, 7000, 10, 45, 20)

    normal = benchmark.BenchmarkOutcome(
        run_id="normal-1",
        mode="normal",
        prompt_hash=prompt_hash,
        started_at=1.0,
        success=True,
        metrics=metrics,
    )
    middleware = benchmark.BenchmarkOutcome(
        run_id="middleware-1",
        mode="middleware",
        prompt_hash=prompt_hash,
        started_at=2.0,
        success=True,
        metrics=metrics,
    )
    benchmark.save_outcome(normal, [sample])
    benchmark.save_outcome(middleware, [sample])

    match = benchmark.latest_opposite_run(prompt_hash, "normal", runs_path)

    assert match is not None
    assert match["run_id"] == "middleware-1"
    assert len(runs_path.read_text().splitlines()) == 3
    assert len(samples_path.read_text().splitlines()) == 3


def test_rouge_scores_identical_and_disjoint_texts():
    assert benchmark.rouge_1("the cat sat", "the cat sat") == 1.0
    assert benchmark.rouge_l("the cat sat", "the cat sat") == 1.0
    assert benchmark.rouge_1("apples oranges", "quantum zebra") == 0.0
    assert benchmark.rouge_l("apples oranges", "quantum zebra") == 0.0
    assert benchmark.rouge_1("", "something") == 0.0
    partial = benchmark.rouge_1("the cat sat", "the dog sat")
    assert 0.0 < partial < 1.0


def test_length_profile_counts_blocks():
    profile = benchmark.length_profile("Hello world.\n\n- item one\n- item two\n\n```python\nx = 1\n```")
    assert profile["words"] == 9
    assert profile["sentences"] == 2
    assert profile["list_blocks"] == 2
    assert profile["code_blocks"] == 1


def test_unique_terms_are_side_specific():
    only_a, only_b = benchmark.unique_terms(
        "The engine performance comparison with displacement details",
        "The engine story about a dragon knight",
    )
    assert "displacement" in only_a
    assert "dragon" in only_b
    assert "engine" not in only_a and "engine" not in only_b


def test_coverage_checklist_uses_middleware_tasks():
    middleware = SimpleNamespace(
        pipeline_result=SimpleNamespace(
            task_results=[
                SimpleNamespace(instruction="Write a short story about discipline"),
                SimpleNamespace(instruction="Extract the key lessons"),
            ]
        )
    )
    items = benchmark.comparison_checklist(middleware)
    assert items == ["Write a short story about discipline", "Extract the key lessons"]
    rows = benchmark.coverage_rows(
        "Here is a short story about discipline and its key lessons.",
        "Here is a short story.",
        items,
    )
    assert rows[0]["Normal INT8"] is True
    assert rows[1] == {
        "Deliverable": "Extract the key lessons",
        "Normal INT8": True,
        "RouGE Middleware": False,
    }


def test_unified_diff_marks_changed_lines():
    diff = benchmark.unified_diff_text("line one\nline two", "line one\nline 2!")
    assert "-line two" in diff
    assert "+line 2!" in diff


def test_judge_pair_parses_winner(monkeypatch):
    seen = {}

    def fake_judge(prompt, **kwargs):
        seen["prompt"] = prompt
        assert kwargs["purpose"] == "judge"
        assert kwargs["baseline_mode"] == "offline:judge"
        return GenerationResult(response="A covers both tasks.\nWINNER: A")

    monkeypatch.setattr(benchmark, "generate_int8", fake_judge)
    verdict = benchmark.judge_pair(
        prompt="do x and y", normal_answer="does x", middleware_answer="does x and y",
        prompt_hash="abc123", slot_order=("middleware", "normal"),
    )
    assert verdict.winner == "middleware"
    assert verdict.first == "middleware"
    assert "Answer A:\ndoes x and y" in seen["prompt"]
    assert "Normal INT8" not in seen["prompt"]
    assert "RouGE Middleware" not in seen["prompt"]
    assert "covers both" in verdict.rationale
    assert verdict.error == ""


def test_judge_pair_default_order_is_deterministic(monkeypatch):
    monkeypatch.setattr(
        benchmark, "generate_int8",
        lambda *args, **kwargs: GenerationResult(response="ok\nWINNER: TIE"),
    )
    first = benchmark.judge_pair(
        prompt="p", normal_answer="N", middleware_answer="M", prompt_hash="same-hash"
    )
    second = benchmark.judge_pair(
        prompt="p", normal_answer="N", middleware_answer="M", prompt_hash="same-hash"
    )
    assert first.first == second.first
    assert first.winner == second.winner == "tie"


def test_judge_pair_tie_and_unparseable(monkeypatch):
    monkeypatch.setattr(
        benchmark, "generate_int8",
        lambda *args, **kwargs: GenerationResult(response="Both equal.\nWINNER: TIE"),
    )
    assert benchmark.judge_pair(
        prompt="p", normal_answer="a", middleware_answer="b", prompt_hash="h"
    ).winner == "tie"

    monkeypatch.setattr(
        benchmark, "generate_int8",
        lambda *args, **kwargs: GenerationResult(response="no verdict here"),
    )
    tie_missing = benchmark.judge_pair(
        prompt="p", normal_answer="a", middleware_answer="b", prompt_hash="h"
    )
    assert tie_missing.winner == "error"
    assert "no WINNER" in tie_missing.error


def test_judge_is_blind_and_position_bias_becomes_a_tie(monkeypatch):
    prompts = []

    def always_a(prompt, **kwargs):
        prompts.append(prompt)
        return GenerationResult(response="The first answer looks fine.\nWINNER: A")

    monkeypatch.setattr(benchmark, "generate_int8", always_a)
    verdict = benchmark.judge_pair(
        prompt="p", normal_answer="NORMAL", middleware_answer="MIDDLEWARE",
        prompt_hash="position-bias",
    )

    assert verdict.winner == "tie"
    assert verdict.stable is False
    assert len(verdict.votes) == 2
    assert set(verdict.votes) == {"normal", "middleware"}
    assert len(prompts) == 2
    for judge_prompt in prompts:
        assert "Normal INT8" not in judge_prompt
        assert "RouGE Middleware" not in judge_prompt


def test_judge_credits_a_win_only_when_both_orders_agree(monkeypatch):
    def content_aware(prompt, **kwargs):
        first = prompt.split("Answer A:\n", 1)[1].split("\n\nAnswer B:", 1)[0]
        tag = "A" if first == "NORMAL" else "B"
        return GenerationResult(response="The complete answer wins.\nWINNER: " + tag)

    monkeypatch.setattr(benchmark, "generate_int8", content_aware)
    verdict = benchmark.judge_pair(
        prompt="p", normal_answer="NORMAL", middleware_answer="MIDDLEWARE",
        prompt_hash="stable-win",
    )

    assert verdict.winner == "normal"
    assert verdict.stable is True
    assert verdict.votes == ("normal", "normal")


def test_judge_pair_never_raises_and_never_runs_timed(monkeypatch):
    monkeypatch.setattr(
        benchmark, "generate_int8",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("engine down")),
    )
    verdict = benchmark.judge_pair(
        prompt="p", normal_answer="a", middleware_answer="b", prompt_hash="h"
    )
    assert verdict.winner == "error"
    assert verdict.error == "engine down"

    # run_benchmark must not consult the judge even when it would explode.
    monkeypatch.setattr(
        benchmark, "judge_pair",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("judge must stay out of the timed path")
        ),
    )
    monkeypatch.setattr(
        benchmark, "generate_int8",
        lambda *args, **kwargs: GenerationResult(response="ok"),
    )
    outcome = benchmark.run_benchmark(
        "test prompt", "normal", persist=False, sampler_factory=FakeSampler
    )
    assert outcome.success

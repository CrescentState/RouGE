"""Run-level benchmarking for direct INT8 and RouGE middleware execution."""

from __future__ import annotations

import csv
import difflib
import hashlib
import json
import os
import re
import threading
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Literal, Sequence

import pynvml

from classifier.segment import segment
from DAG.decompose import (
    GenerationResult,
    generate_int8,
    get_llm_call_count,
    get_llm_call_stats,
    get_llm_token_counts,
    reset_llm_call_count,
)
from pipeline import (
    FINAL_MAX_TOKENS,
    EnergyCostModel,
    PipelineResult,
    run_pipeline,
    set_energy_cost_model,
)


ExecutionMode = Literal["normal", "middleware"]
SAMPLE_INTERVAL_SECONDS = 0.2
PROJECT_ROOT = Path(__file__).resolve().parent
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
RUNS_CSV = EVALUATION_DIR / "benchmark_runs.csv"
SAMPLES_CSV = EVALUATION_DIR / "benchmark_samples.csv"
ANSWERS_JSONL = EVALUATION_DIR / "benchmark_answers.jsonl"
# Protocol defaults: one warm-up, five measured repeats, pinned sampling, and
# a 30 s idle baseline. See benchmark_protocol.py for the full runner.
IDLE_BASELINE_SECONDS = 30.0
PROTOCOL_WARMUP_RUNS = 1
PROTOCOL_REPEATS = 5
PROTOCOL_TEMPERATURE = 0.0
PROTOCOL_SEED = 0

DIRECT_SYSTEM_PROMPT = (
    "Answer every explicit part of the user's request in one coherent, self-contained "
    "response. Produce requested artifacts such as stories, code, letters, or plans in "
    "full rather than describing them. Use clear sections when the request has multiple "
    "deliverables."
)


@dataclass(frozen=True)
class TelemetrySample:
    elapsed_seconds: float
    used_vram_mb: float
    free_vram_mb: float
    power_w: float
    temperature_c: float
    gpu_util_pct: float


@dataclass(frozen=True)
class RunMetrics:
    duration_seconds: float
    sample_count: int
    # Effective GPU energy: the NVML cumulative-counter delta when the device
    # supports it, otherwise the trapezoid integral over power samples.
    energy_joules: float | None = None
    average_power_w: float | None = None
    peak_power_w: float | None = None
    average_used_vram_mb: float | None = None
    peak_used_vram_mb: float | None = None
    minimum_free_vram_mb: float | None = None
    peak_temperature_c: float | None = None
    average_gpu_util_pct: float | None = None
    peak_gpu_util_pct: float | None = None
    # Measurement provenance, so a coarse power-sample estimate is never
    # mistaken for a counter reading.
    gpu_energy_joules: float | None = None
    cpu_energy_joules: float | None = None
    integrated_energy_joules: float | None = None
    energy_source: str = ""


@dataclass
class BenchmarkOutcome:
    run_id: str
    mode: ExecutionMode
    prompt_hash: str
    started_at: float
    success: bool
    metrics: RunMetrics
    answer: str = ""
    error: str = ""
    warnings: list[str] = field(default_factory=list)
    task_count: int = 0
    synthesis_rounds: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_stats: dict[str, tuple[int, int, int]] = field(default_factory=dict)
    truncated: bool = False
    pass_flag: bool = False
    pipeline_result: PipelineResult | None = None
    generation: GenerationResult | None = None


@dataclass(frozen=True)
class IdleBaseline:
    """Whole-device idle draw measured before a protocol session."""

    seconds: float
    gpu_power_w: float | None = None
    cpu_power_w: float | None = None
    gpu_energy_joules: float | None = None
    cpu_energy_joules: float | None = None


def gpu_energy_millijoules(handle) -> float | None:
    """Cumulative GPU energy counter in mJ; None when unsupported."""
    try:
        return float(pynvml.nvmlDeviceGetTotalEnergyConsumption(handle))
    except Exception:
        return None


def cpu_package_energy_microjoules() -> float | None:
    """Best-effort CPU package energy from Linux RAPL; None elsewhere.

    Windows exposes no standard package-energy counter, so the CPU half of
    the protocol is simply reported as unavailable there instead of being
    estimated from a different sensor.
    """
    base = Path("/sys/class/powercap")
    if not base.is_dir():
        return None
    total = 0.0
    found = False
    for entry in sorted(base.iterdir()):
        if re.fullmatch(r"intel-rapl:\d+", entry.name) is None:
            continue  # skip subzones such as intel-rapl:0:1
        try:
            total += float((entry / "energy_uj").read_text().strip())
        except (OSError, ValueError):
            continue
        found = True
    return total if found else None


def _counter_delta(start: float | None, end: float | None) -> float | None:
    """Difference of a monotonic counter, or None when it went backwards."""
    if start is None or end is None or end < start:
        return None
    return end - start


def measure_idle_baseline(
    seconds: float = IDLE_BASELINE_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> IdleBaseline:
    """Measure idle GPU/CPU power over `seconds` using the same counters.

    Run once per session with nothing else on the GPU; the protocol then
    subtracts idle_power * run_duration from each run's energy.
    """
    handle = None
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        handle = None
    gpu_start = gpu_energy_millijoules(handle) if handle is not None else None
    cpu_start = cpu_package_energy_microjoules()
    sleep(seconds)
    gpu_end = gpu_energy_millijoules(handle) if handle is not None else None
    cpu_end = cpu_package_energy_microjoules()
    gpu_delta = _counter_delta(gpu_start, gpu_end)
    cpu_delta = _counter_delta(cpu_start, cpu_end)
    gpu_energy = gpu_delta / 1000.0 if gpu_delta is not None else None
    cpu_energy = cpu_delta / 1_000_000.0 if cpu_delta is not None else None
    positive = seconds > 0
    return IdleBaseline(
        seconds=seconds,
        gpu_power_w=(gpu_energy / seconds) if gpu_energy is not None and positive else None,
        cpu_power_w=(cpu_energy / seconds) if cpu_energy is not None and positive else None,
        gpu_energy_joules=gpu_energy,
        cpu_energy_joules=cpu_energy,
    )


def net_energy_joules(
    energy_joules: float | None,
    idle_power_w: float | None,
    duration_seconds: float,
) -> float | None:
    """Energy above the idle baseline, floored at zero."""
    if energy_joules is None:
        return None
    if idle_power_w is None:
        return energy_joules
    return max(0.0, energy_joules - idle_power_w * duration_seconds)


def measure_energy(
    function: Callable[[], object],
) -> tuple[object, float | None, float | None, float]:
    """Run one callable bracketed by the cumulative GPU/CPU energy counters."""
    handle = None
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        handle = None
    gpu_start = gpu_energy_millijoules(handle) if handle is not None else None
    cpu_start = cpu_package_energy_microjoules()
    started = time.perf_counter()
    value = function()
    wall_seconds = time.perf_counter() - started
    gpu_end = gpu_energy_millijoules(handle) if handle is not None else None
    cpu_end = cpu_package_energy_microjoules()
    gpu_delta = _counter_delta(gpu_start, gpu_end)
    cpu_delta = _counter_delta(cpu_start, cpu_end)
    return (
        value,
        gpu_delta / 1000.0 if gpu_delta is not None else None,
        cpu_delta / 1_000_000.0 if cpu_delta is not None else None,
        wall_seconds,
    )


_CALIBRATION_PROMPT = (
    "You are calibrating a local language model. Read the notes and answer "
    "with one short paragraph.\n\n"
    + (
        "Measurement notes: energy comes from a cumulative counter; time is "
        "split into prompt processing and decoding; the context is reset "
        "before every call. "
    )
    * 6
)


def calibrate_energy_cost_model() -> EnergyCostModel:
    """Fit prefill/decode J-per-token from two short 0.1-style INT8 calls.

    Both calls reset the KV cache and share the prompt, so prefill work is the
    same while decode work differs. Solving the 2x2 energy system gives the
    average power during each phase, converted to J/token. On any failure the
    defaults are returned and the pipeline keeps its current model.
    """
    engine = generate_int8

    def call(max_tokens: int) -> GenerationResult:
        return engine(
            _CALIBRATION_PROMPT,
            request_id=f"calibration:{max_tokens}:{uuid.uuid4().hex[:6]}",
            system_prompt=DIRECT_SYSTEM_PROMPT,
            max_tokens=max_tokens,
            purpose="calibration",
            baseline_mode="calibration",
            temperature=0.0,
            seed=0,
            min_tokens=max_tokens,
            reset_cache=True,
        )

    # The NVML counter updates coarsely: a single 50 ms call can read a 0 J
    # delta. Batch several calls per energy window and divide instead.
    short_calls, long_calls = 8, 3
    try:
        call(8)  # warm the model and CUDA graphs first
        short: list[GenerationResult] = []

        def run_short() -> None:
            for _ in range(short_calls):
                short.append(call(1))

        long: list[GenerationResult] = []

        def run_long() -> None:
            for _ in range(long_calls):
                long.append(call(64))

        _, e_short, _, _ = measure_energy(run_short)
        _, e_long, _, _ = measure_energy(run_long)
    except Exception:
        return EnergyCostModel()
    if e_short is None or e_long is None:
        return EnergyCostModel()
    e1 = e_short / len(short)
    e2 = e_long / len(long)

    t1 = short[-1].timings or {}
    t2 = long[-1].timings or {}
    tp1 = float(t1.get("prompt_ms", 0.0))
    tp2 = float(t2.get("prompt_ms", 0.0))
    td1 = float(t1.get("predicted_ms", 0.0))
    td2 = float(t2.get("predicted_ms", 0.0))
    prompt_n = int(t1.get("prompt_n", short[-1].input_tokens))
    predicted_n = int(t2.get("predicted_n", long[-1].generated_tokens))
    determinant = tp1 * td2 - tp2 * td1
    if (
        prompt_n <= 0
        or predicted_n <= 0
        or abs(determinant) < 1e-9
    ):
        return EnergyCostModel()

    # Timings are milliseconds, energies joules: the powers are 1000x the
    # raw solution of the 2x2 system.
    prefill_power_w = 1000.0 * (e1 * td2 - e2 * td1) / determinant
    decode_power_w = 1000.0 * (tp1 * e2 - tp2 * e1) / determinant
    if prefill_power_w <= 0 or decode_power_w <= 0:
        # One-token calls have ~0 decode time, so fall back to the simpler
        # decomposition instead of discarding the whole calibration.
        if tp1 <= 0 or td2 <= 0:
            return EnergyCostModel()
        prefill_power_w = 1000.0 * e1 / tp1
        decode_power_w = (
            1000.0 * max(0.0, e2 - e1 * tp2 / tp1) / td2
        )
    if (
        not 1.0 <= prefill_power_w <= 500.0
        or not 1.0 <= decode_power_w <= 500.0
    ):
        return EnergyCostModel()

    model = EnergyCostModel(
        prefill_j_per_token=prefill_power_w * (tp1 / 1000.0) / prompt_n,
        decode_j_per_token=decode_power_w * (td2 / 1000.0) / predicted_n,
        calibrated=True,
    )
    set_energy_cost_model(model)
    return model


class TelemetrySampler:
    """Sample whole-device NVIDIA telemetry while one benchmark run executes."""

    def __init__(self, interval_seconds: float = SAMPLE_INTERVAL_SECONDS):
        self.interval_seconds = interval_seconds
        self.samples: list[TelemetrySample] = []
        self.error: str = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = 0.0
        self._handle = None
        self._gpu_energy_start_mj: float | None = None
        self._cpu_energy_start_uj: float | None = None

    def start(self) -> None:
        self._started = time.perf_counter()
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            # Cumulative counters bracket the run; unlike power samples they
            # cannot miss a short spike between polls.
            self._gpu_energy_start_mj = gpu_energy_millijoules(self._handle)
            self._cpu_energy_start_uj = cpu_package_energy_microjoules()
            self._sample_once()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        except Exception as exc:
            self.error = str(exc)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self._sample_once()
            except Exception as exc:
                self.error = str(exc)
                return

    def _sample_once(self) -> None:
        info = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
        utilization = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
        self.samples.append(
            TelemetrySample(
                elapsed_seconds=time.perf_counter() - self._started,
                used_vram_mb=info.used / (1024**2),
                free_vram_mb=info.free / (1024**2),
                power_w=pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0,
                temperature_c=float(
                    pynvml.nvmlDeviceGetTemperature(
                        self._handle, pynvml.NVML_TEMPERATURE_GPU
                    )
                ),
                gpu_util_pct=float(utilization.gpu),
            )
        )

    def stop(self, duration_seconds: float) -> RunMetrics:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 3))
        if self._handle is not None:
            try:
                self._sample_once()
            except Exception as exc:
                self.error = str(exc)
        metrics = aggregate_metrics(self.samples, duration_seconds)
        gpu_delta = _counter_delta(
            self._gpu_energy_start_mj, gpu_energy_millijoules(self._handle)
        )
        cpu_delta = _counter_delta(
            self._cpu_energy_start_uj, cpu_package_energy_microjoules()
        )
        gpu_energy = gpu_delta / 1000.0 if gpu_delta is not None else None
        cpu_energy = cpu_delta / 1_000_000.0 if cpu_delta is not None else None
        return replace(
            metrics,
            energy_joules=(
                gpu_energy if gpu_energy is not None else metrics.energy_joules
            ),
            gpu_energy_joules=gpu_energy,
            cpu_energy_joules=cpu_energy,
            integrated_energy_joules=metrics.energy_joules,
            energy_source=(
                "nvml_counter" if gpu_energy is not None else "power_integration"
            ),
        )


def aggregate_metrics(
    samples: list[TelemetrySample], duration_seconds: float
) -> RunMetrics:
    if not samples:
        return RunMetrics(duration_seconds=duration_seconds, sample_count=0)

    energy_joules = 0.0
    for previous, current in zip(samples, samples[1:]):
        elapsed = max(0.0, current.elapsed_seconds - previous.elapsed_seconds)
        energy_joules += elapsed * (previous.power_w + current.power_w) / 2.0

    def average(values: list[float]) -> float:
        return sum(values) / len(values)

    powers = [sample.power_w for sample in samples]
    used_vram = [sample.used_vram_mb for sample in samples]
    free_vram = [sample.free_vram_mb for sample in samples]
    temperatures = [sample.temperature_c for sample in samples]
    utilization = [sample.gpu_util_pct for sample in samples]
    return RunMetrics(
        duration_seconds=duration_seconds,
        sample_count=len(samples),
        energy_joules=energy_joules,
        average_power_w=average(powers),
        integrated_energy_joules=energy_joules,
        energy_source="power_integration",
        peak_power_w=max(powers),
        average_used_vram_mb=average(used_vram),
        peak_used_vram_mb=max(used_vram),
        minimum_free_vram_mb=min(free_vram),
        peak_temperature_c=max(temperatures),
        average_gpu_util_pct=average(utilization),
        peak_gpu_util_pct=max(utilization),
    )


def prompt_fingerprint(prompt: str) -> str:
    normalized = " ".join(prompt.strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _middleware_token_totals(result: PipelineResult) -> tuple[int, int]:
    generations = list(result.task_results)
    input_tokens = sum(item.input_tokens for item in generations)
    output_tokens = sum(item.generated_tokens for item in generations)
    if result.final_generation is not None:
        input_tokens += result.final_generation.input_tokens
        output_tokens += result.final_generation.generated_tokens
    return input_tokens, output_tokens


def _hit_token_limit(generated_tokens: int, max_tokens_used: int) -> bool:
    """True when a generation consumed its whole budget (likely truncated)."""
    return max_tokens_used > 0 and generated_tokens >= max_tokens_used


def _outcome_truncated(
    pipeline_result: PipelineResult | None, generation: GenerationResult | None
) -> bool:
    flags: list[bool] = []
    if generation is not None:
        flags.append(
            _hit_token_limit(generation.generated_tokens, generation.max_tokens_used)
        )
    if pipeline_result is not None:
        flags.extend(
            _hit_token_limit(
                getattr(task, "generated_tokens", 0),
                getattr(task, "max_tokens_used", 0),
            )
            for task in pipeline_result.task_results
        )
        final = pipeline_result.final_generation
        if final is not None:
            flags.append(
                _hit_token_limit(
                    getattr(final, "generated_tokens", 0),
                    getattr(final, "max_tokens_used", 0),
                )
            )
    return any(flags)


def compute_pass_flag(
    answer: str,
    *,
    error: str = "",
    truncated: bool = False,
    clauses: Sequence[str] = (),
) -> bool:
    return bool(
        not error
        and not truncated
        and answer.strip()
        and (not clauses or all(item_covered(answer, cl) for cl in clauses))
    )


def run_benchmark(
    prompt: str,
    mode: ExecutionMode,
    *,
    run_id: str | None = None,
    persist: bool = True,
    sampler_factory: Callable[[], TelemetrySampler] = TelemetrySampler,
    system_prompt: str = DIRECT_SYSTEM_PROMPT,
    expected_clauses: Sequence[str] | None = None,
) -> BenchmarkOutcome:
    clean_prompt = prompt.strip()
    if not clean_prompt:
        raise ValueError("the prompt is empty")
    if mode not in {"normal", "middleware"}:
        raise ValueError("mode must be 'normal' or 'middleware'")

    identifier = run_id or uuid.uuid4().hex[:12]
    started_at = time.time()
    sampler = sampler_factory()
    sampler.start()
    started = time.perf_counter()
    answer = ""
    error = ""
    warnings: list[str] = []
    task_count = 0
    synthesis_rounds = 0
    input_tokens = 0
    output_tokens = 0
    pipeline_result: PipelineResult | None = None
    generation: GenerationResult | None = None
    reset_llm_call_count()

    try:
        if mode == "normal":
            normal_max_tokens = FINAL_MAX_TOKENS
            if os.getenv("ROUGE_EQUAL_CAPS", "").strip().lower() in {"1", "true", "yes", "on"}:
                from DAG.rule_plan_b import dynamic_max_tokens

                normal_max_tokens = dynamic_max_tokens(clean_prompt, FINAL_MAX_TOKENS)
            generation = generate_int8(
                clean_prompt,
                request_id=f"{identifier}:normal",
                system_prompt=system_prompt,
                max_tokens=normal_max_tokens,
                purpose="normal",
                baseline_mode="normal:int8",
            )
            answer = generation.response
            input_tokens = generation.input_tokens
            output_tokens = generation.generated_tokens
            task_count = 1
        else:
            pipeline_result = run_pipeline(
                clean_prompt, pipeline_id=identifier, system_prompt=system_prompt
            )
            answer = pipeline_result.final_answer
            warnings = list(pipeline_result.warnings)
            task_count = len(pipeline_result.task_results)
            synthesis_rounds = pipeline_result.synthesis_rounds
            input_tokens, output_tokens = _middleware_token_totals(pipeline_result)
    except Exception as exc:
        error = str(exc)
    llm_calls = get_llm_call_count()
    llm_input_tokens, llm_output_tokens = get_llm_token_counts()
    llm_stats = get_llm_call_stats()
    truncated = _outcome_truncated(pipeline_result, generation)
    clauses = list(expected_clauses) if expected_clauses is not None else segment(clean_prompt)
    pass_flag = compute_pass_flag(
        answer,
        error=error,
        truncated=truncated,
        clauses=clauses,
    )

    duration_seconds = time.perf_counter() - started
    metrics = sampler.stop(duration_seconds)
    if sampler.error:
        warnings.append(f"Telemetry sampling was incomplete: {sampler.error}")

    outcome = BenchmarkOutcome(
        run_id=identifier,
        mode=mode,
        prompt_hash=prompt_fingerprint(clean_prompt),
        started_at=started_at,
        success=not error,
        metrics=metrics,
        answer=answer,
        error=error,
        warnings=warnings,
        task_count=task_count,
        synthesis_rounds=synthesis_rounds,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        llm_calls=llm_calls,
        llm_input_tokens=llm_input_tokens,
        llm_output_tokens=llm_output_tokens,
        llm_stats=llm_stats,
        truncated=truncated,
        pass_flag=pass_flag,
        pipeline_result=pipeline_result,
        generation=generation,
    )
    if persist:
        save_outcome(outcome, sampler.samples)
    return outcome


RUN_FIELDS = [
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
    "pass_flag",
    "raw_success",
    "route",
    "call_count",
    "tokens_per_node",
    "synthesis_flag",
    "fallback_flag",
    "energy_source",
]
SAMPLE_FIELDS = ["run_id", "prompt_hash", "mode", *TelemetrySample.__dataclass_fields__]
_CSV_LOCK = threading.Lock()


def _append_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        # ignore: RunMetrics gains provenance fields over time, and an older
        # benchmark_runs.csv keeps its original header.
        writer = csv.DictWriter(
            stream, fieldnames=fieldnames, extrasaction="ignore"
        )
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def _outcome_route_fields(outcome: BenchmarkOutcome) -> dict[str, object]:
    if outcome.mode == "normal":
        route = "INT8:normal"
        tokens_per_node = [outcome.output_tokens]
        fallback_flag = False
    elif outcome.pipeline_result and outcome.pipeline_result.task_results:
        tasks = outcome.pipeline_result.task_results
        route = "+".join(f"{t.engine}:{t.resolved_via}" for t in tasks)
        tokens_per_node = [t.generated_tokens for t in tasks]
        fallback_flag = any(t.resolved_via == "int8_fallback" for t in tasks)
    else:
        route = "none"
        tokens_per_node = []
        fallback_flag = False
    return {
        "pass_flag": outcome.pass_flag,
        "raw_success": outcome.success,
        "route": route,
        "call_count": outcome.llm_calls,
        "tokens_per_node": json.dumps(tokens_per_node),
        "synthesis_flag": outcome.synthesis_rounds > 0,
        "fallback_flag": fallback_flag,
        "energy_source": outcome.metrics.energy_source,
    }


def save_outcome(outcome: BenchmarkOutcome, samples: list[TelemetrySample]) -> None:
    metrics = asdict(outcome.metrics)
    run_row = {
        "run_id": outcome.run_id,
        "timestamp": round(outcome.started_at, 3),
        "prompt_hash": outcome.prompt_hash,
        "mode": outcome.mode,
        "success": outcome.success,
        **metrics,
        "input_tokens": outcome.input_tokens,
        "output_tokens": outcome.output_tokens,
        "task_count": outcome.task_count,
        "synthesis_rounds": outcome.synthesis_rounds,
        "warning_count": len(outcome.warnings),
        "error": outcome.error,
        **_outcome_route_fields(outcome),
    }
    sample_rows = [
        {
            "run_id": outcome.run_id,
            "prompt_hash": outcome.prompt_hash,
            "mode": outcome.mode,
            **asdict(sample),
        }
        for sample in samples
    ]
    with _CSV_LOCK:
        _append_csv(RUNS_CSV, RUN_FIELDS, [run_row])
        _append_csv(SAMPLES_CSV, SAMPLE_FIELDS, sample_rows)
        ANSWERS_JSONL.parent.mkdir(parents=True, exist_ok=True)
        with ANSWERS_JSONL.open("a", encoding="utf-8") as ans_stream:
            ans_stream.write(
                json.dumps(
                    {
                        "run_id": outcome.run_id,
                        "prompt_hash": outcome.prompt_hash,
                        "mode": outcome.mode,
                        "answer": outcome.answer,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def latest_opposite_run(
    prompt_hash: str, mode: ExecutionMode, path: Path = RUNS_CSV
) -> dict[str, str] | None:
    if not path.exists():
        return None
    opposite = "middleware" if mode == "normal" else "normal"
    with path.open(newline="", encoding="utf-8") as stream:
        matches = [
            row
            for row in csv.DictReader(stream)
            if row.get("prompt_hash") == prompt_hash
            and row.get("mode") == opposite
            and row.get("success", "").lower() == "true"
        ]
    return matches[-1] if matches else None


# ---------------------------------------------------------------------------
# Response comparison — Layer 2 (deterministic text metrics) and Layer 3
# (offline LLM judge). All helpers are pure functions over in-memory answer
# strings: nothing here writes answer text to disk, and judge_pair() is never
# called from the timed run_benchmark() path. The UI invokes it only from an
# explicit offline button whose cost is excluded from benchmark metrics.
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "the", "and", "with", "from", "that", "this", "have", "will",
        "your", "their", "there", "which", "about", "into", "over",
        "such", "than", "then", "them", "they", "these", "those",
        "what", "when", "where", "while", "each", "every", "other",
        "more", "most", "some", "very", "just", "also", "only",
        "following", "given", "here", "there",
    }
)
_LIST_LINE_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+\S")


def content_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def length_profile(text: str) -> dict[str, int]:
    lines = text.splitlines()
    return {
        "chars": len(text),
        "words": len(content_words(text)),
        "sentences": len([s for s in re.split(r"[.!?]+", text) if s.strip()]),
        "list_blocks": sum(1 for line in lines if _LIST_LINE_RE.match(line)),
        "code_blocks": text.count("```") // 2,
    }


def rouge_1(answer_a: str, answer_b: str) -> float:
    """Symmetric unigram F1 (no reference answer exists, so recall-only
    ROUGE would be arbitrary — F1 treats both answers equally)."""
    counts_a, counts_b = Counter(content_words(answer_a)), Counter(content_words(answer_b))
    if not counts_a or not counts_b:
        return 0.0
    overlap = sum((counts_a & counts_b).values())
    precision = overlap / sum(counts_b.values())
    recall = overlap / sum(counts_a.values())
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _lcs_length(words_a: list[str], words_b: list[str]) -> int:
    previous = [0] * (len(words_b) + 1)
    for word_a in words_a:
        current = [0]
        for index, word_b in enumerate(words_b, start=1):
            if word_a == word_b:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def rouge_l(answer_a: str, answer_b: str, cap_words: int = 1000) -> float:
    """Symmetric ROUGE-L F1 over word sequences (capped for speed)."""
    words_a = content_words(answer_a)[:cap_words]
    words_b = content_words(answer_b)[:cap_words]
    if not words_a or not words_b:
        return 0.0
    longest = _lcs_length(words_a, words_b)
    precision = longest / len(words_b)
    recall = longest / len(words_a)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def unique_terms(answer_a: str, answer_b: str, limit: int = 10) -> tuple[list[str], list[str]]:
    """Distinctive content words per side (length > 3, stopwords removed)."""
    counts_a = Counter(
        word for word in content_words(answer_a) if len(word) > 3 and word not in _STOPWORDS
    )
    counts_b = Counter(
        word for word in content_words(answer_b) if len(word) > 3 and word not in _STOPWORDS
    )
    only_a = [word for word, _ in (counts_a - counts_b).most_common(limit)]
    only_b = [word for word, _ in (counts_b - counts_a).most_common(limit)]
    return only_a, only_b


def checklist_keywords(item: str) -> list[str]:
    keywords: list[str] = []
    for word in content_words(item):
        if len(word) >= 4 and word not in _STOPWORDS and word not in keywords:
            keywords.append(word)
    return keywords


def item_covered(answer: str, item: str) -> bool:
    keywords = checklist_keywords(item)
    if not keywords:
        return True
    lowered = answer.lower()
    hits = sum(
        1
        for keyword in keywords
        if re.search(r"\b" + re.escape(keyword) + r"(?:es|s)?\b", lowered)
        is not None
    )
    return hits / len(keywords) >= 0.5


def check_log_ground_truth(
    answer: str,
    ground_truth_path: Path | None = None,
) -> dict[str, object]:
    """Score log-analysis answers against ground_truth.json (e.g. E1001:4)."""
    candidates = [
        ground_truth_path,
        EVALUATION_DIR / "data" / "ground_truth.json",
        PROJECT_ROOT / "ground_truth.json",
    ]
    path = next((p for p in candidates if p is not None and p.exists()), None)
    if path is None:
        return {"exact_match": False, "matched": {}, "missing": ["ground_truth.json_missing"]}
    expected: dict[str, int] = json.loads(path.read_text(encoding="utf-8"))
    matched: dict[str, bool] = {}
    missing: list[str] = []
    for code, count in expected.items():
        pat_after = re.compile(rf"\b{re.escape(code)}\b[^\n\d]{{0,30}}\b{count}\b")
        pat_before = re.compile(rf"\b{count}\b[^\n]{{0,20}}\b{re.escape(code)}\b")
        ok = bool(pat_after.search(answer) or pat_before.search(answer))
        matched[code] = ok
        if not ok:
            missing.append(code)
    return {"exact_match": not missing, "matched": matched, "missing": missing}


_LOG_STATUS_RE = re.compile(r"\bstatus=(\d{3})\b")
_LOG_LEVEL_RE = re.compile(r"\b(ERROR|WARN|INFO)\b")
_LOG_MSG_RE = re.compile(r'\bmsg="([^"]+)"')
_ALPHA_WORD_RE = re.compile(r"\b[a-zA-Z]{2,}\b")


def score_mixed_answer(answer: str, prompt: str) -> dict[str, object]:
    """Score a mixed_prompt() answer against exact log status counts, top error msg, and summary."""
    status_counts: Counter[int] = Counter()
    error_msgs: Counter[str] = Counter()
    all_msgs: Counter[str] = Counter()

    for line in prompt.splitlines():
        st_m = _LOG_STATUS_RE.search(line)
        if not st_m:
            continue
        code = int(st_m.group(1))
        status_counts[code] += 1
        msg_m = _LOG_MSG_RE.search(line)
        if msg_m:
            msg = msg_m.group(1)
            all_msgs[msg] += 1
            lvl_m = _LOG_LEVEL_RE.search(line)
            if code >= 500 or (lvl_m and lvl_m.group(1) == "ERROR"):
                error_msgs[msg] += 1

    msg_pool = error_msgs if error_msgs else all_msgs
    top_msgs: list[str] = []
    if msg_pool:
        max_freq = max(msg_pool.values())
        top_msgs = sorted(m for m, c in msg_pool.items() if c == max_freq)

    status_checks: dict[int, bool] = {}
    for code, count in sorted(status_counts.items()):
        p1 = re.compile(rf"\b{code}\b[^\n\d]{{0,30}}\b{count}\b")
        p2 = re.compile(rf"\b{count}\b[^\n]{{0,20}}\b{code}\b")
        status_checks[code] = bool(p1.search(answer) or p2.search(answer))

    status_counts_ok = bool(status_counts) and all(status_checks.values())
    lowered = answer.lower()
    top_error_message_ok = bool(top_msgs) and any(m.lower() in lowered for m in top_msgs)

    # At least one prose paragraph with >= 20 alphabetic words (not just numbers/lists)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", answer) if p.strip()]
    if not paragraphs and answer.strip():
        paragraphs = [answer.strip()]
    summary_paragraph_ok = any(len(_ALPHA_WORD_RE.findall(p)) >= 20 for p in paragraphs)

    return {
        "status_counts_ok": status_counts_ok,
        "top_error_message_ok": top_error_message_ok,
        "summary_paragraph_ok": summary_paragraph_ok,
        "all_ok": status_counts_ok and top_error_message_ok and summary_paragraph_ok,
        "status_checks": status_checks,
        "expected_status_counts": dict(sorted(status_counts.items())),
        "expected_top_error_messages": top_msgs,
    }


def comparison_checklist(middleware_outcome: BenchmarkOutcome) -> list[str]:
    """Deliverable checklist from what middleware actually executed.

    Both answers are scored against this same list, so the comparison is
    fair even though Normal never decomposes.
    """
    pipeline_result = getattr(middleware_outcome, "pipeline_result", None)
    if pipeline_result is not None:
        tasks = getattr(pipeline_result, "task_results", []) or []
        if tasks:
            return [task.instruction for task in tasks]
        classification = getattr(pipeline_result, "classification", None)
        clauses = getattr(classification, "clauses", []) or []
        if clauses:
            return [clause.text for clause in clauses]
    return []


def coverage_rows(
    normal_answer: str, middleware_answer: str, items: list[str]
) -> list[dict[str, object]]:
    return [
        {
            "Deliverable": item[:80],
            "Normal INT8": item_covered(normal_answer, item),
            "RouGE Middleware": item_covered(middleware_answer, item),
        }
        for item in items
    ]


def unified_diff_text(normal_answer: str, middleware_answer: str, context: int = 3) -> str:
    return "\n".join(
        difflib.unified_diff(
            normal_answer.splitlines(),
            middleware_answer.splitlines(),
            fromfile="Normal INT8",
            tofile="RouGE Middleware",
            lineterm="",
            n=context,
        )
    )


JUDGE_SYSTEM_PROMPT = (
    "You judge two answers to the same user prompt. Score COMPLETENESS "
    "(every explicit deliverable answered), CORRECTNESS, and EXECUTION QUALITY "
    "(requested artifacts are actually produced, not described). Do not reward "
    "an answer for being longer, for using headings, or for listing more items; "
    "ignore formatting unless the user asked for it. Penalize meta-commentary that "
    "explains what the answer would do instead of doing it. Start with two to "
    "three sentences of reasoning, then a final line with exactly one of: "
    "WINNER: A  or  WINNER: B  or  WINNER: TIE. Judge only the answers."
)
_WINNER_RE = re.compile(r"^\s*WINNER\s*:\s*(A|B|TIE)\s*$", re.IGNORECASE | re.MULTILINE)


@dataclass
class JudgeVerdict:
    prompt_hash: str
    winner: str  # "normal" | "middleware" | "tie" | "error"
    rationale: str = ""
    raw: str = ""
    error: str = ""
    first: str = "normal"  # which mode was shown as Answer A
    stable: bool = True  # both answer orders agreed (or a single order was requested)
    votes: tuple[str, ...] = ()  # one verdict per order that ran


def _ask_judge(
    prompt: str,
    texts: dict[str, str],
    first: str,
    second: str,
    request_id: str,
) -> tuple[str | None, str, str, str]:
    """One blind judgment call. Returns (winner, rationale, raw, error)."""
    judge_prompt = (
        f"User prompt:\n{prompt}\n\n"
        f"Answer A:\n{texts[first]}\n\n"
        f"Answer B:\n{texts[second]}"
    )
    try:
        generation = generate_int8(
            judge_prompt,
            request_id=request_id,
            system_prompt=JUDGE_SYSTEM_PROMPT,
            max_tokens=256,
            purpose="judge",
            baseline_mode="offline:judge",
        )
    except Exception as exc:
        return None, "", "", str(exc)
    raw = generation.response
    match = _WINNER_RE.search(raw)
    if match is None:
        return None, "", raw, "no WINNER line parsed"
    tag = match.group(1).upper()
    return {"A": first, "B": second, "TIE": "tie"}[tag], raw[: match.start()].strip(), raw, ""


def judge_pair(
    *,
    prompt: str,
    normal_answer: str,
    middleware_answer: str,
    prompt_hash: str,
    request_id: str | None = None,
    slot_order: tuple[str, str] | None = None,
) -> JudgeVerdict:
    """Offline pairwise judgment on INT8. Never called from run_benchmark.

    Answers are blind (no mode labels) and, unless an explicit slot_order is
    given, judged twice with the slots swapped. A verdict is reported as a
    win only when both orders agree; a position-biased judge that always
    picks "Answer A" therefore produces a tie, not a fake win. The first
    order is seeded by prompt hash, hence reproducible.
    """
    import random

    texts = {"normal": normal_answer, "middleware": middleware_answer}
    if slot_order is None:
        first_order = random.Random(prompt_hash).choice(
            [("normal", "middleware"), ("middleware", "normal")]
        )
        orders: list[tuple[str, str]] = [
            first_order,
            (first_order[1], first_order[0]),
        ]
    else:
        orders = [slot_order]

    outcomes = []
    for index, order in enumerate(orders):
        rid = request_id or f"{prompt_hash}:judge"
        if index == 1:
            rid = f"{rid}:swap"
        outcomes.append(_ask_judge(prompt, texts, order[0], order[1], rid))

    first_slot = orders[0][0]
    valid = [
        (index, order, winner, rationale)
        for index, (order, (winner, rationale, _raw, _error)) in enumerate(
            zip(orders, outcomes)
        )
        if winner is not None
    ]
    if not valid:
        return JudgeVerdict(
            prompt_hash=prompt_hash,
            winner="error",
            raw=outcomes[0][2],
            error=outcomes[0][3],
            first=first_slot,
            stable=False,
        )

    if len(orders) == 1:
        _, _, winner, rationale = valid[0]
        return JudgeVerdict(
            prompt_hash=prompt_hash,
            winner=winner,
            rationale=rationale,
            raw=outcomes[0][2],
            first=first_slot,
            stable=True,
            votes=(winner,),
        )

    if len(valid) == 1:
        index, order, winner, rationale = valid[0]
        other_index = 1 - index
        other_reason = outcomes[other_index][3] or "no verdict"
        return JudgeVerdict(
            prompt_hash=prompt_hash,
            winner=winner,
            rationale=(
                f"{rationale}\n\nOnly one of the two answer orders produced a "
                f"verdict ({other_reason}), so this is not order-stable."
            ).strip(),
            raw=outcomes[index][2],
            first=order[0],
            stable=False,
            votes=(winner,),
        )

    votes = tuple(winner for _, _, winner, _ in valid)
    if len(set(votes)) == 1:
        return JudgeVerdict(
            prompt_hash=prompt_hash,
            winner=votes[0],
            rationale=valid[0][3],
            raw=outcomes[valid[0][0]][2],
            first=first_slot,
            stable=True,
            votes=votes,
        )

    order_names = ("A-first", "B-first")
    detail = "; ".join(
        f"{order_names[index]} chose {winner}"
        for index, _order, winner, _rationale in valid
    )
    return JudgeVerdict(
        prompt_hash=prompt_hash,
        winner="tie",
        rationale=(
            f"Order-dependent judgment: {detail}. The judge changed its winner "
            "when the answers were swapped, so neither answer is credited with "
            "a win."
        ),
        raw=outcomes[valid[0][0]][2],
        first=first_slot,
        stable=False,
        votes=votes,
    )

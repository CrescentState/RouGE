"""S0 measurement foundation: establish what the benchmark can actually resolve.

Runs the six measurements that must precede any Normal-vs-Middleware claim:

0.1 model speed ceiling  - prefill/decode tok/s and J/token on INT4 and INT8
0.2 call overhead        - time and joules per one-token call
0.3 prefill scaling      - cost of re-ingesting 200 / 1k / 2k / 3.5k tokens
0.4 noise floor          - coefficient of variation over 20 identical calls
0.5 idle and telemetry   - idle watts, sample interval, counter vs integration
0.6 token estimate error - len//4 against the real tokenizer

Requires the RouGE API (both models loaded) because every number is measured
through /generate or /token-count. GPU energy comes from the cumulative NVML
counter, CPU package energy from Linux RAPL when readable.

Usage:
    python s0_foundation.py                 # all tests
    python s0_foundation.py --tests 0.4,0.5 # a subset
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import pynvml
import requests

from benchmark import (
    SAMPLE_INTERVAL_SECONDS,
    TelemetrySampler,
    aggregate_metrics,
    cpu_package_energy_microjoules,
    gpu_energy_millijoules,
)
from classifier import estimate_tokens
from DAG.decompose import API_URL, count_int8_tokens, generate_int4, generate_int8

PROJECT_ROOT = Path(__file__).resolve().parent
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
S0_CSV = EVALUATION_DIR / "s0_measurements.csv"
SYSTEM_PROMPT = "You are a helpful AI assistant. Answer concisely."
FILLER = (
    "The quick brown fox jumps over the lazy dog while the engineer records "
    "every measurement carefully. "
)
STYLE_TEXTS = {
    "prose": FILLER,
    "code": (
        "def process_batch(items):\n"
        "    return [transform(item) for item in items if item.valid]\n"
    ),
    "json": (
        '{"request_id": "abc123", "engine": "INT8", "tokens": 512, '
        '"status": "ok"}\n'
    ),
    "log": (
        "2024-06-15T13:45:01Z ERROR code=503 latency=0.26 retries=3 "
        "user_id=918273\n"
    ),
    "list": "- first item with details\n- second item with more details\n",
}


# --------------------------------------------------------------------------- #
# Energy probe: cumulative counters bracketing one call
# --------------------------------------------------------------------------- #
class EnergyProbe:
    """Measure one call with the same counters the protocol uses.

    Unlike sampling instantaneous power, the cumulative NVML counter cannot
    miss a spike between polls. CPU package energy is best effort (Linux
    RAPL); it stays None where no counter is readable.
    """

    def __init__(self) -> None:
        self.wall_seconds = 0.0
        self.gpu_energy_joules: float | None = None
        self.cpu_energy_joules: float | None = None
        self.counter_available = False
        self.counter_stalled = False
        self._started = 0.0
        self._handle = None
        self._gpu_start: float | None = None
        self._cpu_start: float | None = None
        self._initialized = False

    def __enter__(self) -> "EnergyProbe":
        self._started = time.perf_counter()
        try:
            pynvml.nvmlInit()
            self._initialized = True
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._handle = None
        self._gpu_start = (
            gpu_energy_millijoules(self._handle)
            if self._handle is not None
            else None
        )
        self._cpu_start = cpu_package_energy_microjoules()
        self.counter_available = self._gpu_start is not None
        return self

    def __exit__(self, *exc_info) -> bool:
        self.wall_seconds = time.perf_counter() - self._started
        gpu_end = (
            gpu_energy_millijoules(self._handle)
            if self._handle is not None
            else None
        )
        cpu_end = cpu_package_energy_microjoules()
        if (
            self._gpu_start is not None
            and gpu_end is not None
            and gpu_end >= self._gpu_start
        ):
            delta_mj = gpu_end - self._gpu_start
            self.gpu_energy_joules = delta_mj / 1000.0
            # A zero delta on a call that clearly took time means the counter
            # did not advance: flag it instead of reporting a trustworthy 0 J.
            self.counter_stalled = delta_mj == 0 and self.wall_seconds > 0.05
        if (
            self._cpu_start is not None
            and cpu_end is not None
            and cpu_end >= self._cpu_start
        ):
            self.cpu_energy_joules = (cpu_end - self._cpu_start) / 1_000_000.0
        if self._initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
        return False


@dataclass(frozen=True)
class CallMeasurement:
    engine: str
    wall_seconds: float
    gpu_energy_joules: float | None
    cpu_energy_joules: float | None
    input_tokens: int
    generated_tokens: int
    prefill_tokens_per_second: float | None
    decode_tokens_per_second: float | None
    max_tokens_used: int
    answer: str = ""
    counter_available: bool = False
    counter_stalled: bool = False
    prompt_n: int = 0
    predicted_n: int = 0


def _rate(tokens: float | int | None, milliseconds: float | None) -> float | None:
    if not tokens or not milliseconds or milliseconds <= 0:
        return None
    return float(tokens) / (milliseconds / 1000.0)


def generate_once(
    engine: str,
    prompt: str,
    max_tokens: int,
    *,
    run_id: str,
    min_tokens: int = 0,
    reset_cache: bool = False,
):
    generate = generate_int4 if engine == "INT4" else generate_int8
    return generate(
        prompt,
        request_id=f"s0:{run_id}:{engine}:{uuid.uuid4().hex[:6]}",
        system_prompt=SYSTEM_PROMPT,
        max_tokens=max_tokens,
        purpose="s0",
        baseline_mode="s0:measurement",
        # Deterministic and length-controlled: EOS is masked until
        # min_tokens, so an early stop cannot skew energy per token.
        temperature=0.0,
        seed=0,
        min_tokens=min_tokens,
        reset_cache=reset_cache,
    )


def _measurement(probe: EnergyProbe, generation) -> CallMeasurement:
    timings = generation.timings or {}
    prompt_n = int(timings.get("prompt_n", generation.input_tokens))
    predicted_n = int(timings.get("predicted_n", generation.generated_tokens))
    return CallMeasurement(
        engine="",
        wall_seconds=probe.wall_seconds,
        gpu_energy_joules=probe.gpu_energy_joules,
        cpu_energy_joules=probe.cpu_energy_joules,
        input_tokens=generation.input_tokens,
        generated_tokens=generation.generated_tokens,
        prefill_tokens_per_second=_rate(prompt_n, timings.get("prompt_ms")),
        decode_tokens_per_second=_rate(predicted_n, timings.get("predicted_ms")),
        max_tokens_used=generation.max_tokens_used,
        answer=generation.response,
        counter_available=probe.counter_available,
        counter_stalled=probe.counter_stalled,
        prompt_n=prompt_n,
        predicted_n=predicted_n,
    )


def measure_call(
    engine: str,
    prompt: str,
    max_tokens: int,
    *,
    run_id: str,
    min_tokens: int = 0,
    reset_cache: bool = False,
) -> CallMeasurement:
    with EnergyProbe() as probe:
        generation = generate_once(
            engine,
            prompt,
            max_tokens,
            run_id=run_id,
            min_tokens=min_tokens,
            reset_cache=reset_cache,
        )
    return _measurement(probe, generation)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def median_or_none(values: Sequence[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return statistics.median(present) if present else None


def linear_slope(
    xs: Sequence[float | None], ys: Sequence[float | None]
) -> float | None:
    """Least-squares slope of y over x, ignoring incomplete pairs."""
    pairs = [
        (float(x), float(y))
        for x, y in zip(xs, ys)
        if x is not None and y is not None
    ]
    if len(pairs) < 2:
        return None
    mean_x = sum(x for x, _ in pairs) / len(pairs)
    mean_y = sum(y for _, y in pairs) / len(pairs)
    denominator = sum((x - mean_x) ** 2 for x, _ in pairs)
    if denominator == 0:
        return None
    return sum((x - mean_x) * (y - mean_y) for x, y in pairs) / denominator


def coefficient_of_variation(values: Sequence[float | None]) -> float | None:
    """Standard deviation over mean; the smallest trustworthy relative gap."""
    present = [float(value) for value in values if value is not None]
    if len(present) < 2:
        return None
    mean = statistics.mean(present)
    if mean == 0:
        return None
    return statistics.stdev(present) / abs(mean)


def formatted_token_count(prompt: str) -> int:
    return count_int8_tokens(
        prompt,
        system_prompt=SYSTEM_PROMPT,
        reserved_output_tokens=1,
        safety_margin_tokens=0,
    ).input_tokens


def calibrated_prompt(target_tokens: int, filler: str = FILLER) -> str:
    """Repeat `filler` until the formatted prompt is close to the target."""
    overhead = formatted_token_count("")

    def count(repetitions: int) -> int:
        return formatted_token_count(filler * repetitions) - overhead

    low, high = 0, max(1, target_tokens // 8)
    while count(high) < target_tokens:
        high *= 2
    while low < high:
        middle = (low + high + 1) // 2
        if count(middle) <= target_tokens:
            low = middle
        else:
            high = middle - 1
    return filler * low


def nonce_prompt(base: str) -> str:
    """Same payload, unique prefix: forces re-ingest instead of a KV-cache hit."""
    return f"Session {uuid.uuid4().hex}. {base}"


# --------------------------------------------------------------------------- #
# Result collection
# --------------------------------------------------------------------------- #
class Results:
    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []

    def add(
        self,
        test_id: str,
        test_name: str,
        case: str,
        metric: str,
        value: object,
        unit: str = "",
        notes: str = "",
    ) -> None:
        self.rows.append(
            {
                "timestamp": round(time.time(), 3),
                "test_id": test_id,
                "test_name": test_name,
                "case": case,
                "metric": metric,
                "value": "" if value is None else value,
                "unit": unit,
                "notes": notes,
            }
        )

    def show(self) -> None:
        current = None
        for row in self.rows:
            group = (row["test_id"], row["test_name"])
            if group != current:
                current = group
                print(f"\n[{row['test_id']}] {row['test_name']}")
            value = row["value"]
            shown = "n/a" if value == "" else value
            print(
                f"  {row['case']:<28} {row['metric']:<32} "
                f"{shown} {row['unit']}".rstrip()
            )


# --------------------------------------------------------------------------- #
# S0 tests
# --------------------------------------------------------------------------- #
def test_speed_ceiling(
    results: Results, engines: Sequence[str], repeats: int = 10
) -> None:
    base = calibrated_prompt(512)
    per_engine: dict[str, float] = {}
    measurements: dict[str, list[CallMeasurement]] = {engine: [] for engine in engines}
    for engine in engines:
        measure_call(
            engine, nonce_prompt(base), 16, run_id="ceiling:warmup", min_tokens=16
        )
    # Alternate engines within each repeat instead of running all INT4 and
    # then all INT8: clock/thermal drift then hits both engines equally.
    for index in range(repeats):
        for engine in engines:
            measurements[engine].append(
                measure_call(
                    engine,
                    nonce_prompt(base),
                    256,
                    run_id=f"ceiling:{index}",
                    min_tokens=256,
                )
            )
    for engine, runs in measurements.items():
        prefill = median_or_none([run.prefill_tokens_per_second for run in runs])
        decode = median_or_none([run.decode_tokens_per_second for run in runs])
        joules_per_token = median_or_none(
            [
                run.gpu_energy_joules / run.generated_tokens
                for run in runs
                if run.gpu_energy_joules is not None and run.generated_tokens
            ]
        )
        if joules_per_token is not None:
            per_engine[engine] = joules_per_token
        cpu_joules_per_token = median_or_none(
            [
                run.cpu_energy_joules / run.generated_tokens
                for run in runs
                if run.cpu_energy_joules is not None and run.generated_tokens
            ]
        )
        results.add("0.1", "Model speed ceiling", engine, "prefill_tokens_per_second", prefill, "tok/s")
        results.add("0.1", "Model speed ceiling", engine, "decode_tokens_per_second", decode, "tok/s")
        results.add("0.1", "Model speed ceiling", engine, "gpu_joules_per_token", joules_per_token, "J/token")
        results.add("0.1", "Model speed ceiling", engine, "cpu_joules_per_token", cpu_joules_per_token, "J/token", "" if cpu_joules_per_token is not None else "unavailable: no CPU package energy counter")
        results.add("0.1", "Model speed ceiling", engine, "median_wall_seconds", median_or_none([run.wall_seconds for run in runs]), "s")
        results.add("0.1", "Model speed ceiling", engine, "median_generated_tokens", median_or_none([run.generated_tokens for run in runs]), "tokens", "must be equal across engines")
        results.add("0.1", "Model speed ceiling", engine, "energy_counter_available", any(run.counter_available for run in runs), "bool")
        results.add("0.1", "Model speed ceiling", engine, "energy_counter_stalled", any(run.counter_stalled for run in runs), "bool", "true means a 0 J reading is suspect")
    if "INT4" in per_engine and "INT8" in per_engine and per_engine["INT4"]:
        results.add(
            "0.1",
            "Model speed ceiling",
            "INT8 vs INT4",
            "gpu_joules_per_token_ratio",
            per_engine["INT8"] / per_engine["INT4"],
            "x",
            "1.0 means no energy headroom for routing to INT4",
        )


def test_call_overhead(results: Results, calls: int = 200) -> None:
    prompt = calibrated_prompt(512)
    measure_call("INT8", prompt, 1, run_id="overhead:warmup", min_tokens=1)
    # One measurement window around all calls, then divide: per-call counter
    # reads are dominated by counter quantization at ~1 J per call.
    with EnergyProbe() as probe:
        for index in range(calls):
            generate_once(
                "INT8", prompt, 1, run_id=f"overhead:{index}", min_tokens=1
            )
    gpu_per_call = (
        probe.gpu_energy_joules / calls
        if probe.gpu_energy_joules is not None
        else None
    )
    cpu_per_call = (
        probe.cpu_energy_joules / calls
        if probe.cpu_energy_joules is not None
        else None
    )
    results.add("0.2", "Call overhead", "INT8", "calls", calls, "count")
    results.add("0.2", "Call overhead", "INT8", "wall_seconds_per_call", probe.wall_seconds / calls, "s", "GPU-only energy below")
    results.add("0.2", "Call overhead", "INT8", "gpu_joules_per_call", gpu_per_call, "J", "GPU-only")
    results.add("0.2", "Call overhead", "INT8", "cpu_joules_per_call", cpu_per_call, "J", "" if cpu_per_call is not None else "unavailable: no CPU package energy counter")
    results.add("0.2", "Call overhead", "INT8", "total_gpu_joules", probe.gpu_energy_joules, "J", f"{calls} calls, GPU-only")
    results.add("0.2", "Call overhead", "INT8", "energy_counter_stalled", probe.counter_stalled, "bool", "true means a 0 J reading is suspect")


def test_prefill_scaling(
    results: Results,
    lengths: Sequence[int] = (200, 1000, 2000, 3500),
    repeats: int = 3,
) -> None:
    points: list[tuple[float, float | None, float | None]] = []
    for length in lengths:
        base = calibrated_prompt(length)
        measure_call(
            "INT8",
            nonce_prompt(base),
            1,
            run_id=f"prefill:warmup:{length}",
            min_tokens=1,
            reset_cache=True,
        )
        runs = [
            measure_call(
                "INT8",
                nonce_prompt(base),
                1,
                run_id=f"prefill:{length}:{index}",
                min_tokens=1,
                reset_cache=True,
            )
            for index in range(repeats)
        ]
        token_count = median_or_none([run.input_tokens for run in runs])
        wall = median_or_none([run.wall_seconds for run in runs])
        energy = median_or_none([run.gpu_energy_joules for run in runs])
        prompt_n = median_or_none([run.prompt_n for run in runs])
        case = f"{length} target"
        results.add("0.3", "Prefill scaling", case, "input_tokens", token_count, "tokens")
        results.add("0.3", "Prefill scaling", case, "prompt_n", prompt_n, "tokens", "tokens actually evaluated after cache reset")
        results.add(
            "0.3",
            "Prefill scaling",
            case,
            "prompt_n_minus_input_tokens",
            (prompt_n - token_count)
            if prompt_n is not None and token_count is not None
            else None,
            "tokens",
            "0 means the cold prefill covered the whole prompt",
        )
        results.add("0.3", "Prefill scaling", case, "wall_seconds", wall, "s")
        results.add("0.3", "Prefill scaling", case, "gpu_joules", energy, "J", "GPU-only")
        if token_count is not None:
            points.append((token_count, wall, energy))
    results.add("0.3", "Prefill scaling", "fit", "seconds_per_token", linear_slope([p[0] for p in points], [p[1] for p in points]), "s/token")
    results.add("0.3", "Prefill scaling", "fit", "gpu_joules_per_token", linear_slope([p[0] for p in points], [p[2] for p in points]), "J/token")


def test_noise_floor(results: Results, calls: int = 20) -> None:
    prompt = calibrated_prompt(512)
    measure_call("INT8", prompt, 64, run_id="noise:warmup", min_tokens=64)
    # Fixed output length + temperature 0: remaining variance is hardware,
    # not different EOS points.
    runs = [
        measure_call("INT8", prompt, 64, run_id=f"noise:{index}", min_tokens=64)
        for index in range(calls)
    ]
    for metric, values in (
        ("wall_seconds", [run.wall_seconds for run in runs]),
        ("gpu_joules", [run.gpu_energy_joules for run in runs]),
    ):
        present = [value for value in values if value is not None]
        results.add("0.4", "Noise floor", metric, "mean", statistics.mean(present) if present else None, "s" if metric == "wall_seconds" else "J")
        results.add("0.4", "Noise floor", metric, "stdev", statistics.stdev(present) if len(present) > 1 else None, "s" if metric == "wall_seconds" else "J")
        results.add("0.4", "Noise floor", metric, "coefficient_of_variation", coefficient_of_variation(values), "ratio", "discard claims below this")
        results.add("0.4", "Noise floor", metric, "min", min(present) if present else None, "s" if metric == "wall_seconds" else "J")
        results.add("0.4", "Noise floor", metric, "max", max(present) if present else None, "s" if metric == "wall_seconds" else "J")
    generated = [run.generated_tokens for run in runs]
    results.add("0.4", "Noise floor", "output_length", "distinct_generated_tokens", len(set(generated)), "count", "must be 1 with min_tokens=max_tokens")
    results.add("0.4", "Noise floor", "output_length", "median_generated_tokens", median_or_none(generated), "tokens")
    results.add("0.4", "Noise floor", "energy", "counter_stalled_runs", sum(1 for run in runs if run.counter_stalled), "count", "0 J readings that are suspect")


def test_idle_telemetry(
    results: Results,
    seconds: float = 60.0,
    interval: float = SAMPLE_INTERVAL_SECONDS,
    discard_seconds: float = 5.0,
) -> None:
    sampler = TelemetrySampler(interval_seconds=interval)
    sampler.start()
    # Clock/power state needs a few seconds to settle; discard that head.
    time.sleep(discard_seconds)
    handle = None
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        handle = None
    gpu_start = gpu_energy_millijoules(handle) if handle is not None else None
    cpu_start = cpu_package_energy_microjoules()
    window_start = time.perf_counter()
    time.sleep(seconds)
    duration = time.perf_counter() - window_start
    gpu_end = gpu_energy_millijoules(handle) if handle is not None else None
    cpu_end = cpu_package_energy_microjoules()
    sampler.stop(duration)
    if sampler.error:
        results.add("0.5", "Idle and telemetry check", "sampler", "error", sampler.error, "", "telemetry sampling incomplete")

    gpu_energy = (
        (gpu_end - gpu_start) / 1000.0
        if gpu_start is not None and gpu_end is not None and gpu_end >= gpu_start
        else None
    )
    cpu_energy = (
        (cpu_end - cpu_start) / 1_000_000.0
        if cpu_start is not None and cpu_end is not None and cpu_end >= cpu_start
        else None
    )
    steady = [
        sample
        for sample in sampler.samples
        if sample.elapsed_seconds >= discard_seconds
    ]
    integrated = aggregate_metrics(steady, duration)
    elapsed = [sample.elapsed_seconds for sample in steady]
    intervals = [later - earlier for earlier, later in zip(elapsed, elapsed[1:])]
    median_interval = median_or_none(intervals)

    results.add("0.5", "Idle and telemetry check", "idle", "discard_seconds", discard_seconds, "s")
    results.add("0.5", "Idle and telemetry check", "idle", "gpu_watts_counter", (gpu_energy / duration) if gpu_energy is not None else None, "W", "from nvmlDeviceGetTotalEnergyConsumption, GPU-only")
    results.add("0.5", "Idle and telemetry check", "idle", "gpu_watts_integrated", (integrated.energy_joules / duration) if integrated.energy_joules is not None else None, "W", "trapezoid over steady-state power samples, GPU-only")
    results.add("0.5", "Idle and telemetry check", "idle", "cpu_watts", (cpu_energy / duration) if cpu_energy is not None else None, "W", "" if cpu_energy is not None else "unavailable: no CPU package energy counter")
    if gpu_energy is not None and integrated.energy_joules:
        results.add(
            "0.5",
            "Idle and telemetry check",
            "idle",
            "counter_vs_integrated_pct",
            (gpu_energy - integrated.energy_joules) / integrated.energy_joules * 100.0,
            "%",
        )
    results.add("0.5", "Idle and telemetry check", "sampling", "sample_count", len(steady), "samples")
    results.add("0.5", "Idle and telemetry check", "sampling", "median_interval", median_interval, "s")
    results.add("0.5", "Idle and telemetry check", "sampling", "min_interval", min(intervals) if intervals else None, "s")
    results.add("0.5", "Idle and telemetry check", "sampling", "max_interval", max(intervals) if intervals else None, "s")
    slow = [
        value for value in intervals if median_interval and value > 2 * median_interval
    ]
    results.add("0.5", "Idle and telemetry check", "sampling", "slow_interval_count", len(slow), "count", "single-sample artifacts")
    if steady:
        hottest = max(steady, key=lambda sample: sample.power_w)
        results.add("0.5", "Idle and telemetry check", "sampling", "peak_power", hottest.power_w, "W", f"at {hottest.elapsed_seconds:.2f}s")


def test_token_estimate_error(results: Results) -> None:
    styles = list(STYLE_TEXTS)
    lengths = (30, 60, 120, 240, 480, 900, 1400, 2000, 2800, 3500)
    ratios: list[float] = []
    for index, length in enumerate(lengths):
        style = styles[index % len(styles)]
        prompt = calibrated_prompt(length, filler=STYLE_TEXTS[style])
        estimate = estimate_tokens(prompt)
        actual = formatted_token_count(prompt)
        ratio = actual / estimate if estimate else None
        if ratio is not None:
            ratios.append(ratio)
        case = f"{style} {length}"
        results.add("0.6", "Token estimate error", case, "len_div_4", estimate, "tokens")
        results.add("0.6", "Token estimate error", case, "token_count", actual, "tokens")
        results.add("0.6", "Token estimate error", case, "actual_over_estimate", ratio, "x")
    results.add("0.6", "Token estimate error", "summary", "median_ratio", median_or_none(ratios), "x")
    results.add("0.6", "Token estimate error", "summary", "max_ratio", max(ratios) if ratios else None, "x", "worst underestimate")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
TESTS: dict[str, tuple[str, Callable[..., None]]] = {
    "0.1": ("Model speed ceiling", test_speed_ceiling),
    "0.2": ("Call overhead", test_call_overhead),
    "0.3": ("Prefill scaling", test_prefill_scaling),
    "0.4": ("Noise floor", test_noise_floor),
    "0.5": ("Idle and telemetry check", test_idle_telemetry),
    "0.6": ("Token estimate error", test_token_estimate_error),
}


def api_reachable(timeout: float = 3.0) -> bool:
    try:
        response = requests.get(f"{API_URL}/telemetry", timeout=timeout)
        response.raise_for_status()
        return True
    except Exception:
        return False


def _append_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "test_id",
        "test_name",
        "case",
        "metric",
        "value",
        "unit",
        "notes",
    ]
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tests", default="0.1,0.2,0.3,0.4,0.5,0.6")
    parser.add_argument("--engines", default="INT4,INT8")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--calls", type=int, default=200, help="0.2 call-overhead window")
    parser.add_argument("--noise-calls", type=int, default=20, help="0.4 noise-floor repeats")
    parser.add_argument("--idle-seconds", type=float, default=60.0)
    parser.add_argument("--discard-seconds", type=float, default=5.0)
    parser.add_argument("--sample-interval", type=float, default=SAMPLE_INTERVAL_SECONDS)
    parser.add_argument("--no-persist", action="store_true")
    args = parser.parse_args(argv)

    if not api_reachable():
        print(
            f"RouGE API is not reachable at {API_URL}. Start it with both models "
            "loaded before running S0."
        )
        return 1

    selected = [item.strip() for item in args.tests.split(",") if item.strip()]
    unknown = [item for item in selected if item not in TESTS]
    if unknown:
        print(f"Unknown test id(s): {', '.join(unknown)}")
        return 1

    engines = [item.strip().upper() for item in args.engines.split(",") if item.strip()]
    results = Results()
    for test_id in selected:
        name, function = TESTS[test_id]
        print(f"Running {test_id} {name} ...")
        if test_id == "0.1":
            function(results, engines, repeats=args.repeats)
        elif test_id == "0.2":
            function(results, calls=args.calls)
        elif test_id == "0.3":
            function(results, repeats=args.repeats)
        elif test_id == "0.4":
            function(results, calls=args.noise_calls)
        elif test_id == "0.5":
            function(
                results,
                seconds=args.idle_seconds,
                interval=args.sample_interval,
                discard_seconds=args.discard_seconds,
            )
        else:
            function(results)

    results.show()
    if not args.no_persist:
        _append_csv(S0_CSV, results.rows)
        print(f"\nSaved {len(results.rows)} rows to {S0_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

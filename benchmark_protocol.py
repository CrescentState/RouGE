"""Repeated-run benchmark protocol for Normal INT8 vs RouGE middleware.

The protocol follows the common testing rules:

* one warm-up run per mode, excluded from statistics;
* at least five measured repeats per mode, interleaved to spread thermal
  drift, with medians reported;
* the same user prompt and system prompt for both modes (the middleware's
  internal leaf/synthesis directives remain architecture-specific);
* a 30 s idle baseline measured beforehand and subtracted from energy;
* fixed max_tokens from the harness constants, temperature 0 and a fixed
  seed;
* the baseline for every comparison is a single INT8 call (Normal mode);
* a run passes only when every clause of the prompt has a deliverable in
  the answer and the answer was not truncated at the token limit.

GPU energy comes from NVML's cumulative ``nvmlDeviceGetTotalEnergyConsumption``
counter when available (see ``benchmark.TelemetrySampler``); CPU package
energy comes from Linux RAPL when readable. Both are optional and reported as
unavailable rather than estimated from another sensor.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import statistics
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from benchmark import (
    DIRECT_SYSTEM_PROMPT,
    IDLE_BASELINE_SECONDS,
    PROTOCOL_REPEATS,
    PROTOCOL_SEED,
    PROTOCOL_TEMPERATURE,
    PROTOCOL_WARMUP_RUNS,
    BenchmarkOutcome,
    IdleBaseline,
    TelemetrySampler,
    calibrate_energy_cost_model,
    item_covered,
    measure_idle_baseline,
    net_energy_joules,
    prompt_fingerprint,
    run_benchmark,
)
from classifier import classify

PROJECT_ROOT = Path(__file__).resolve().parent
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
PROTOCOL_RUNS_CSV = EVALUATION_DIR / "protocol_runs.csv"
PROTOCOL_SUMMARY_CSV = EVALUATION_DIR / "protocol_summary.csv"


def _flag_on(name: str) -> bool:
    raw = os.getenv(name)
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


@contextmanager
def pinned_sampling(
    temperature: float | None = PROTOCOL_TEMPERATURE,
    seed: int | None = PROTOCOL_SEED,
):
    """Pin sampling for the duration of the block (the API calls read env)."""
    names = ("ROUGE_TEMPERATURE", "ROUGE_SEED")
    previous = {name: os.environ.get(name) for name in names}
    if temperature is not None:
        os.environ["ROUGE_TEMPERATURE"] = str(float(temperature))
    if seed is not None:
        os.environ["ROUGE_SEED"] = str(int(seed))
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


_PAYLOAD_WORDS = frozenset(
    {
        "this", "that", "these", "those", "the", "below", "above", "following",
        "log", "logs", "file", "files", "text", "data", "document", "documents",
        "incident", "incidents", "report", "reports", "input", "inputs",
        "provided", "given", "attached", "content", "contents",
    }
)


def _deliverable(clause) -> str:
    """Clause directive without its data payload.

    A clause like "Analyze this log: <300 lines>" asks for an analysis, not a
    repetition of the log; scoring coverage against the payload would fail a
    good answer just for not echoing its input.
    """
    text = clause.text
    payload = getattr(clause, "payload", "") or ""
    if payload and payload in text:
        text = text.replace(payload, " ")
    lines = text.splitlines()
    if len(lines) > 1:
        head = lines[0].strip()
        # "Analyze this log:" / "Summarize this report:" - the rest is data.
        if head.endswith(":") or len(head) <= 80:
            text = head
    text = " ".join(text.split())
    if text.endswith(":"):
        # A bare preamble ("Analyze this log:") is not itself a deliverable:
        # drop it when the words after the verb only refer to the payload.
        remainder = " ".join(text.split()[1:])
        meaningful = [
            word
            for word in re.findall(r"[a-z0-9]+", remainder.lower())
            if len(word) >= 4 and word not in _PAYLOAD_WORDS
        ]
        if not meaningful:
            return ""
    return text


def prompt_clauses(prompt: str) -> list[str]:
    """Deliverables the answer must cover, from the project's segmenter."""
    try:
        classification = classify(prompt, prompt_id="protocol")
        clauses = [
            _deliverable(clause)
            for clause in classification.clauses
            if _deliverable(clause)
        ]
    except Exception:
        clauses = []
    return clauses or [prompt.strip()]


@dataclass(frozen=True)
class CompletenessCheck:
    complete: bool
    clauses: tuple[str, ...]
    covered: tuple[bool, ...]

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(
            clause
            for clause, ok in zip(self.clauses, self.covered)
            if not ok
        )


def check_completeness(answer: str, clauses: Sequence[str]) -> CompletenessCheck:
    """Every clause needs a deliverable (keyword coverage, project heuristic)."""
    covered = tuple(item_covered(answer, clause) for clause in clauses)
    return CompletenessCheck(
        complete=bool(covered) and all(covered),
        clauses=tuple(clauses),
        covered=covered,
    )


@dataclass
class ProtocolRun:
    outcome: BenchmarkOutcome
    repeat_index: int
    warmup: bool
    completeness: CompletenessCheck
    pass_flag: bool
    net_gpu_energy_joules: float | None = None
    net_cpu_energy_joules: float | None = None


def _protocol_run(
    outcome: BenchmarkOutcome,
    *,
    clauses: Sequence[str],
    idle_baseline: IdleBaseline | None,
    repeat_index: int,
    warmup: bool,
) -> ProtocolRun:
    completeness = check_completeness(outcome.answer, clauses)
    duration = outcome.metrics.duration_seconds
    gpu_idle = idle_baseline.gpu_power_w if idle_baseline else None
    cpu_idle = idle_baseline.cpu_power_w if idle_baseline else None
    pass_flag = bool(
        outcome.success
        and not outcome.truncated
        and completeness.complete
        and outcome.answer.strip()
    )
    return ProtocolRun(
        outcome=outcome,
        repeat_index=repeat_index,
        warmup=warmup,
        completeness=completeness,
        pass_flag=pass_flag,
        net_gpu_energy_joules=net_energy_joules(
            outcome.metrics.energy_joules, gpu_idle, duration
        ),
        net_cpu_energy_joules=net_energy_joules(
            outcome.metrics.cpu_energy_joules, cpu_idle, duration
        ),
    )


MEDIAN_SOURCES: dict[str, Callable[[ProtocolRun], float | int | None]] = {
    "duration_seconds": lambda run: run.outcome.metrics.duration_seconds,
    "gpu_energy_joules": lambda run: run.outcome.metrics.gpu_energy_joules,
    "net_gpu_energy_joules": lambda run: run.net_gpu_energy_joules,
    "cpu_energy_joules": lambda run: run.outcome.metrics.cpu_energy_joules,
    "net_cpu_energy_joules": lambda run: run.net_cpu_energy_joules,
    "integrated_energy_joules": lambda run: run.outcome.metrics.integrated_energy_joules,
    "peak_used_vram_mb": lambda run: run.outcome.metrics.peak_used_vram_mb,
    "mean_gpu_util_pct": lambda run: run.outcome.metrics.average_gpu_util_pct,
    "input_tokens": lambda run: run.outcome.input_tokens,
    "output_tokens": lambda run: run.outcome.output_tokens,
    "llm_calls": lambda run: run.outcome.llm_calls,
    "llm_input_tokens": lambda run: run.outcome.llm_input_tokens,
    "llm_output_tokens": lambda run: run.outcome.llm_output_tokens,
}


def median_or_none(values: Sequence[float | int | None]) -> float | None:
    present = [value for value in values if value is not None]
    return statistics.median(present) if present else None


@dataclass
class ModeSummary:
    mode: str
    prompt_hash: str
    repeats: int
    warmups: int
    passes: int
    pass_rate: float
    medians: dict[str, float | None] = field(default_factory=dict)


def summarize_mode(mode: str, runs: Sequence[ProtocolRun]) -> ModeSummary:
    measured = [
        run for run in runs if run.outcome.mode == mode and not run.warmup
    ]
    warmups = [
        run for run in runs if run.outcome.mode == mode and run.warmup
    ]
    passes = sum(1 for run in measured if run.pass_flag)
    return ModeSummary(
        mode=mode,
        prompt_hash=measured[0].outcome.prompt_hash if measured else "",
        repeats=len(measured),
        warmups=len(warmups),
        passes=passes,
        pass_rate=(passes / len(measured)) if measured else 0.0,
        medians={
            name: median_or_none([source(run) for run in measured])
            for name, source in MEDIAN_SOURCES.items()
        },
    )


@dataclass
class ProtocolResult:
    session_id: str
    prompt_hash: str
    clauses: tuple[str, ...]
    idle_baseline: IdleBaseline | None
    runs: list[ProtocolRun]
    summaries: dict[str, ModeSummary]


def run_protocol(
    prompt: str,
    *,
    modes: Sequence[str] = ("normal", "middleware"),
    repeats: int = PROTOCOL_REPEATS,
    warmup: int = PROTOCOL_WARMUP_RUNS,
    idle_seconds: float = IDLE_BASELINE_SECONDS,
    idle_baseline: IdleBaseline | None = None,
    persist: bool = True,
    sampler_factory: Callable[[], TelemetrySampler] = TelemetrySampler,
    temperature: float = PROTOCOL_TEMPERATURE,
    seed: int = PROTOCOL_SEED,
    session_id: str | None = None,
    calibrate: bool = False,
) -> ProtocolResult:
    clean_prompt = prompt.strip()
    if not clean_prompt:
        raise ValueError("the prompt is empty")
    if repeats < 5:
        raise ValueError("the protocol requires at least 5 measured repeats")
    if warmup < 1:
        raise ValueError("the protocol requires at least 1 warm-up run")
    unknown = set(modes) - {"normal", "middleware"}
    if unknown:
        raise ValueError(f"unknown mode(s): {', '.join(sorted(unknown))}")

    clauses = prompt_clauses(clean_prompt)
    if idle_baseline is None:
        idle_baseline = measure_idle_baseline(idle_seconds)
    if calibrate:
        # Short 0.1-style run: fills pipeline.ENERGY_MODEL with live J/token
        # constants instead of the hardcoded break-even defaults.
        cost_model = calibrate_energy_cost_model()
        print(
            "Cost model: prefill="
            f"{cost_model.prefill_j_per_token:.4f} J/token, decode="
            f"{cost_model.decode_j_per_token:.4f} J/token "
            f"(calibrated={cost_model.calibrated})"
        )

    runs: list[ProtocolRun] = []
    with pinned_sampling(temperature, seed):
        for mode in modes:
            for _ in range(warmup):
                outcome = run_benchmark(
                    clean_prompt,
                    mode,
                    persist=False,
                    sampler_factory=sampler_factory,
                )
                runs.append(
                    _protocol_run(
                        outcome,
                        clauses=clauses,
                        idle_baseline=idle_baseline,
                        repeat_index=-1,
                        warmup=True,
                    )
                )
        for index in range(repeats):
            iter_modes = (
                tuple(reversed(modes))
                if (_flag_on("ROUGE_FIX_BENCH_ORDER") and index % 2 == 1)
                else modes
            )
            extra_kwargs = (
                {"system_prompt": DIRECT_SYSTEM_PROMPT}
                if _flag_on("ROUGE_FIX_BENCH_PROMPT")
                else {}
            )
            for mode in iter_modes:
                outcome = run_benchmark(
                    clean_prompt,
                    mode,
                    persist=False,
                    sampler_factory=sampler_factory,
                    **extra_kwargs,
                )
                runs.append(
                    _protocol_run(
                        outcome,
                        clauses=clauses,
                        idle_baseline=idle_baseline,
                        repeat_index=index,
                        warmup=False,
                    )
                )

    result = ProtocolResult(
        session_id=session_id or uuid.uuid4().hex[:12],
        prompt_hash=prompt_fingerprint(clean_prompt),
        clauses=tuple(clauses),
        idle_baseline=idle_baseline,
        runs=runs,
        summaries={mode: summarize_mode(mode, runs) for mode in modes},
    )
    if persist:
        save_protocol_result(result)
    return result


PROTOCOL_RUN_FIELDS = [
    "session_id",
    "run_id",
    "timestamp",
    "prompt_hash",
    "mode",
    "repeat_index",
    "warmup",
    "success",
    "pass_flag",
    "complete",
    "truncated",
    "duration_seconds",
    "gpu_energy_joules",
    "net_gpu_energy_joules",
    "cpu_energy_joules",
    "net_cpu_energy_joules",
    "integrated_energy_joules",
    "energy_source",
    "idle_gpu_power_w",
    "idle_cpu_power_w",
    "peak_used_vram_mb",
    "mean_gpu_util_pct",
    "input_tokens",
    "output_tokens",
    "llm_calls",
    "llm_input_tokens",
    "llm_output_tokens",
    "task_count",
    "error",
]
PROTOCOL_SUMMARY_FIELDS = [
    "session_id",
    "timestamp",
    "prompt_hash",
    "mode",
    "repeats",
    "warmups",
    "passes",
    "pass_rate",
    *(f"median_{name}" for name in MEDIAN_SOURCES),
]


def _append_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def save_protocol_result(result: ProtocolResult) -> None:
    timestamp = round(time.time(), 3)
    idle_gpu = result.idle_baseline.gpu_power_w if result.idle_baseline else None
    idle_cpu = result.idle_baseline.cpu_power_w if result.idle_baseline else None
    run_rows = [
        {
            "session_id": result.session_id,
            "run_id": run.outcome.run_id,
            "timestamp": round(run.outcome.started_at, 3),
            "prompt_hash": run.outcome.prompt_hash,
            "mode": run.outcome.mode,
            "repeat_index": run.repeat_index,
            "warmup": run.warmup,
            "success": run.outcome.success,
            "pass_flag": run.pass_flag,
            "complete": run.completeness.complete,
            "truncated": run.outcome.truncated,
            "duration_seconds": run.outcome.metrics.duration_seconds,
            "gpu_energy_joules": run.outcome.metrics.gpu_energy_joules,
            "net_gpu_energy_joules": run.net_gpu_energy_joules,
            "cpu_energy_joules": run.outcome.metrics.cpu_energy_joules,
            "net_cpu_energy_joules": run.net_cpu_energy_joules,
            "integrated_energy_joules": run.outcome.metrics.integrated_energy_joules,
            "energy_source": run.outcome.metrics.energy_source,
            "idle_gpu_power_w": idle_gpu,
            "idle_cpu_power_w": idle_cpu,
            "peak_used_vram_mb": run.outcome.metrics.peak_used_vram_mb,
            "mean_gpu_util_pct": run.outcome.metrics.average_gpu_util_pct,
            "input_tokens": run.outcome.input_tokens,
            "output_tokens": run.outcome.output_tokens,
            "llm_calls": run.outcome.llm_calls,
            "llm_input_tokens": run.outcome.llm_input_tokens,
            "llm_output_tokens": run.outcome.llm_output_tokens,
            "task_count": run.outcome.task_count,
            "error": run.outcome.error,
        }
        for run in result.runs
    ]
    summary_rows = [
        {
            "session_id": result.session_id,
            "timestamp": timestamp,
            "prompt_hash": summary.prompt_hash,
            "mode": summary.mode,
            "repeats": summary.repeats,
            "warmups": summary.warmups,
            "passes": summary.passes,
            "pass_rate": summary.pass_rate,
            **{f"median_{name}": value for name, value in summary.medians.items()},
        }
        for summary in result.summaries.values()
    ]
    _append_csv(PROTOCOL_RUNS_CSV, PROTOCOL_RUN_FIELDS, run_rows)
    _append_csv(PROTOCOL_SUMMARY_CSV, PROTOCOL_SUMMARY_FIELDS, summary_rows)


def format_summary(result: ProtocolResult) -> str:
    lines = [
        f"Prompt hash: {result.prompt_hash}  session: {result.session_id}",
        f"Clauses ({len(result.clauses)}): "
        + " | ".join(clause[:60] for clause in result.clauses),
    ]
    if result.idle_baseline is not None:
        baseline = result.idle_baseline
        lines.append(
            f"Idle baseline over {baseline.seconds:.0f}s: "
            f"GPU {baseline.gpu_power_w if baseline.gpu_power_w is not None else 'unavailable'} W, "
            f"CPU {baseline.cpu_power_w if baseline.cpu_power_w is not None else 'unavailable'} W"
        )
    for mode, summary in result.summaries.items():
        medians = summary.medians
        lines.append(
            f"[{mode}] repeats={summary.repeats} warmups={summary.warmups} "
            f"pass={summary.passes}/{summary.repeats} ({summary.pass_rate:.0%}) "
            f"median wall={_fmt(medians.get('duration_seconds'))} s "
            f"median GPU energy={_fmt(medians.get('net_gpu_energy_joules'))} J "
            f"median CPU energy={_fmt(medians.get('net_cpu_energy_joules'))} J "
            f"median peak VRAM={_fmt(medians.get('peak_used_vram_mb'))} MB "
            f"median GPU util={_fmt(medians.get('mean_gpu_util_pct'))} % "
            f"median tokens in/out={_fmt(medians.get('input_tokens'))}/"
            f"{_fmt(medians.get('output_tokens'))} "
            f"median LLM calls={_fmt(medians.get('llm_calls'))}"
        )
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the repeated benchmark protocol (warm-up, idle baseline, medians)."
    )
    parser.add_argument("--prompt", required=True, help="user prompt to benchmark")
    parser.add_argument(
        "--modes", default="normal,middleware", help="comma-separated modes"
    )
    parser.add_argument("--repeats", type=int, default=PROTOCOL_REPEATS)
    parser.add_argument("--warmup", type=int, default=PROTOCOL_WARMUP_RUNS)
    parser.add_argument("--idle-seconds", type=float, default=IDLE_BASELINE_SECONDS)
    parser.add_argument("--temperature", type=float, default=PROTOCOL_TEMPERATURE)
    parser.add_argument("--seed", type=int, default=PROTOCOL_SEED)
    parser.add_argument("--no-persist", action="store_true")
    args = parser.parse_args(argv)

    result = run_protocol(
        args.prompt,
        modes=[mode.strip() for mode in args.modes.split(",") if mode.strip()],
        repeats=args.repeats,
        warmup=args.warmup,
        idle_seconds=args.idle_seconds,
        temperature=args.temperature,
        seed=args.seed,
        persist=not args.no_persist,
        calibrate=True,
    )
    print(format_summary(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

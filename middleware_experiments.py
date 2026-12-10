"""Middleware experiments: S8.1, S8.2, S7.1, S10.1, S4.4.

Each experiment is a matrix of cases (prompts) x conditions (mode + switches).
Every cell runs one warm-up plus repeats, interleaved, with medians reported:

S8.1  synthesis vs concatenation on an additive prompt (summary + code)
S8.2  which dependency types justify synthesis (independent / sequential /
      backreference / explicit transform)
S7.1  two independent 256-token leaves: parallel vs sequential decode
S10.1 Normal INT8 vs middleware concat on a mixed prompt at 40/110/200/300
      log lines: the crossover point
S4.4  planner cost, and confirmation that a deterministic split skips it

GPU energy comes from the cumulative NVML counter, idle-subtracted; CPU
package energy is reported when the platform exposes it.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from benchmark import (
    BenchmarkOutcome,
    IdleBaseline,
    calibrate_energy_cost_model,
    measure_idle_baseline,
    net_energy_joules,
    run_benchmark,
)
from benchmark_protocol import (
    CompletenessCheck,
    check_completeness,
    pinned_sampling,
    prompt_clauses,
)
from gen_test_prompts import mixed_prompt

PROJECT_ROOT = Path(__file__).resolve().parent
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
EXPERIMENTS_CSV = EVALUATION_DIR / "middleware_experiments.csv"

S8_PROMPT = (
    "Summarize this incident report in three bullet points: the API gateway "
    "returned HTTP 502 for 12% of requests after a deploy saturated the "
    "database connection pool and rolling back restored latency.\n\n"
    "Write a Python function counting HTTP status codes in a log line."
)

S7_PROMPT = (
    "Extract every HTTP status code from this log: 200, 502, 200, 404, 500.\n\n"
    "Write a four-line poem about reliability."
)

PLANNER_PROMPT = (
    "Given the messy notes below, decide what needs doing and do it: the "
    "gateway log shows repeated 502s, a deploy changed the pool size, users "
    "saw timeouts."
)


def _has_code_block(answer: str) -> bool:
    return "```" in answer


def _unique_emails(answer: str) -> bool:
    emails = re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", answer)
    return bool(emails) and len(emails) == len(set(emails))


def _valid_json(answer: str) -> bool:
    match = re.search(r"\{.*\}", answer, re.DOTALL)
    if match is None:
        return False
    try:
        json.loads(match.group(0))
    except ValueError:
        return False
    return True


DEPENDENCY_CASES: dict[str, tuple[str, Callable[[str], bool] | None]] = {
    "independent": (
        "Extract every HTTP status code from this log: 200, 502, 404, 500."
        "\n\nWrite a four-line poem about reliability.",
        None,
    ),
    "sequential": (
        "Extract every HTTP status code from this log: 200, 502, 404, 500."
        "\n\nAfter that, write a Python function handling those codes.",
        _has_code_block,
    ),
    "backreference": (
        "Extract every email address from this text: a@x.com, b@y.com, "
        "a@x.com, c@z.com.\n\nList them without duplicates.",
        _unique_emails,
    ),
    "transformative": (
        "Extract the error messages from this log: gateway down, missing "
        "page, gateway down.\n\nWrite a single JSON object combining both "
        "lists.",
        _valid_json,
    ),
}


@contextmanager
def temporary_env(values: dict[str, str]):
    previous = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@dataclass
class MatrixRun:
    experiment: str
    case: str
    condition: str
    mode: str
    repeat_index: int
    warmup: bool
    outcome: BenchmarkOutcome
    completeness: CompletenessCheck
    pass_flag: bool
    validator: bool | None
    net_gpu_energy_joules: float | None
    net_cpu_energy_joules: float | None


def _run_once(
    experiment: str,
    case: str,
    condition: str,
    mode: str,
    env: dict[str, str],
    prompt: str,
    clauses: Sequence[str],
    idle: IdleBaseline | None,
    repeat_index: int,
    warmup: bool,
    validator: Callable[[str], bool] | None,
) -> MatrixRun:
    # Pin temperature 0 and a fixed seed: condition differences must come
    # from the switch, not sampling luck.
    with temporary_env(env), pinned_sampling():
        outcome = run_benchmark(prompt, mode, persist=False)
    completeness = check_completeness(outcome.answer, clauses)
    duration = outcome.metrics.duration_seconds
    return MatrixRun(
        experiment=experiment,
        case=case,
        condition=condition,
        mode=mode,
        repeat_index=repeat_index,
        warmup=warmup,
        outcome=outcome,
        completeness=completeness,
        pass_flag=bool(
            outcome.success
            and not outcome.truncated
            and completeness.complete
            and outcome.answer.strip()
        ),
        validator=validator(outcome.answer) if validator else None,
        net_gpu_energy_joules=net_energy_joules(
            outcome.metrics.energy_joules,
            idle.gpu_power_w if idle else None,
            duration,
        ),
        net_cpu_energy_joules=net_energy_joules(
            outcome.metrics.cpu_energy_joules,
            idle.cpu_power_w if idle else None,
            duration,
        ),
    )


def _median(values: Sequence[float | int | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return statistics.median(present) if present else None


SUMMARY_SOURCES: dict[str, Callable[[MatrixRun], float | int | None]] = {
    "duration_seconds": lambda run: run.outcome.metrics.duration_seconds,
    "gpu_energy_joules": lambda run: run.outcome.metrics.gpu_energy_joules,
    "net_gpu_energy_joules": lambda run: run.net_gpu_energy_joules,
    "net_cpu_energy_joules": lambda run: run.net_cpu_energy_joules,
    "peak_used_vram_mb": lambda run: run.outcome.metrics.peak_used_vram_mb,
    "mean_gpu_util_pct": lambda run: run.outcome.metrics.average_gpu_util_pct,
    "input_tokens": lambda run: run.outcome.input_tokens,
    "output_tokens": lambda run: run.outcome.output_tokens,
    "llm_calls": lambda run: run.outcome.llm_calls,
    "planner_calls": lambda run: run.outcome.llm_stats.get("planner", (0, 0, 0))[0],
    "planner_generated_tokens": lambda run: run.outcome.llm_stats.get("planner", (0, 0, 0))[2],
    "task_count": lambda run: run.outcome.task_count,
    "answer_chars": lambda run: len(run.outcome.answer),
}


@dataclass
class ConditionSummary:
    case: str
    condition: str
    runs: int
    passes: int
    pass_rate: float
    validator_rate: float | None
    medians: dict[str, float | None] = field(default_factory=dict)


def summarize(case: str, condition: str, runs: Sequence[MatrixRun]) -> ConditionSummary:
    measured = [
        run
        for run in runs
        if run.case == case and run.condition == condition and not run.warmup
    ]
    passes = sum(1 for run in measured if run.pass_flag)
    validator_runs = [
        run.validator for run in measured if run.validator is not None
    ]
    return ConditionSummary(
        case=case,
        condition=condition,
        runs=len(measured),
        passes=passes,
        pass_rate=(passes / len(measured)) if measured else 0.0,
        validator_rate=(
            sum(1 for value in validator_runs if value) / len(validator_runs)
            if validator_runs
            else None
        ),
        medians={
            name: _median([source(run) for run in measured])
            for name, source in SUMMARY_SOURCES.items()
        },
    )


@dataclass
class MatrixResult:
    experiment: str
    clauses: dict[str, tuple[str, ...]]
    runs: list[MatrixRun]
    summaries: dict[str, ConditionSummary]


@dataclass(frozen=True)
class ExperimentSpec:
    title: str
    cases: dict[str, tuple[str, Callable[[str], bool] | None]]
    conditions: dict[str, tuple[str, dict[str, str]]]


def run_matrix(
    experiment: str,
    spec: ExperimentSpec,
    *,
    repeats: int = 5,
    warmup: int = 1,
    idle: IdleBaseline | None = None,
    persist: bool = True,
    cases: Sequence[str] | None = None,
) -> MatrixResult:
    if repeats < 5:
        raise ValueError("the protocol requires at least 5 measured repeats")
    selected_cases = {
        case: value
        for case, value in spec.cases.items()
        if cases is None or case in cases
    }
    if not selected_cases:
        raise ValueError("no matching cases")
    clauses = {
        case: tuple(prompt_clauses(prompt))
        for case, (prompt, _validator) in selected_cases.items()
    }
    runs: list[MatrixRun] = []
    for case, (prompt, validator) in selected_cases.items():
        for condition, (mode, env) in spec.conditions.items():
            for _ in range(warmup):
                runs.append(
                    _run_once(
                        experiment, case, condition, mode, env, prompt,
                        clauses[case], idle, -1, True, validator,
                    )
                )
    for index in range(repeats):
        for case, (prompt, validator) in selected_cases.items():
            for condition, (mode, env) in spec.conditions.items():
                runs.append(
                    _run_once(
                        experiment, case, condition, mode, env, prompt,
                        clauses[case], idle, index, False, validator,
                    )
                )
    result = MatrixResult(
        experiment=experiment,
        clauses=clauses,
        runs=runs,
        summaries={
            f"{case}/{condition}": summarize(case, condition, runs)
            for case in selected_cases
            for condition in spec.conditions
        },
    )
    if persist:
        save_result(result)
    return result


EXPERIMENTS: dict[str, ExperimentSpec] = {
    "s8.1": ExperimentSpec(
        "Synthesis vs concatenation (additive summary + code)",
        {"additive": (S8_PROMPT, None)},
        {
            "synthesis": ("middleware", {"ROUGE_SYNTHESIS_POLICY": "always"}),
            "concat": ("middleware", {"ROUGE_SYNTHESIS_POLICY": "never"}),
        },
    ),
    "s8.2": ExperimentSpec(
        "Which dependency types justify synthesis",
        DEPENDENCY_CASES,
        {
            # Force decomposition: a below-break-even prompt would answer
            # directly and the synthesis policy would never apply.
            "synthesis": (
                "middleware",
                {"ROUGE_SYNTHESIS_POLICY": "always", "ROUGE_BREAKEVEN": "0"},
            ),
            "concat": (
                "middleware",
                {"ROUGE_SYNTHESIS_POLICY": "never", "ROUGE_BREAKEVEN": "0"},
            ),
        },
    ),
    "s7.1": ExperimentSpec(
        "Two independent 256-token leaves: parallel vs sequential",
        {"two_leaves": (S7_PROMPT, None)},
        {
            "parallel": (
                "middleware",
                {
                    "ROUGE_LEAF_WORKERS": "4",
                    "ROUGE_PARALLEL_SLOTS": "1",
                    "ROUGE_LEAF_MIN_TOKENS": "256",
                },
            ),
            "sequential": (
                "middleware",
                {
                    "ROUGE_LEAF_WORKERS": "1",
                    "ROUGE_LEAF_MIN_TOKENS": "256",
                },
            ),
        },
    ),
    "s10.1": ExperimentSpec(
        "Normal INT8 vs middleware concat across payload sizes",
        {
            f"{lines} lines": (mixed_prompt(lines), None)
            for lines in (40, 110, 200, 300)
        },
        {
            "normal": ("normal", {}),
            "middleware_concat": (
                "middleware",
                {"ROUGE_SYNTHESIS_POLICY": "never"},
            ),
        },
    ),
    "s4.4": ExperimentSpec(
        "Planner cost and deterministic-split skip",
        {
            "deterministic": (S7_PROMPT, None),
            "planner_required": (PLANNER_PROMPT, None),
        },
        {"middleware": ("middleware", {"ROUGE_BREAKEVEN": "0"})},
    ),
}


EXPERIMENT_RUN_FIELDS = [
    "experiment",
    "case",
    "condition",
    "mode",
    "repeat_index",
    "warmup",
    "run_id",
    "timestamp",
    "prompt_hash",
    "success",
    "pass_flag",
    "complete",
    "truncated",
    "validator",
    "missing_clauses",
    "duration_seconds",
    "gpu_energy_joules",
    "net_gpu_energy_joules",
    "net_cpu_energy_joules",
    "peak_used_vram_mb",
    "mean_gpu_util_pct",
    "input_tokens",
    "output_tokens",
    "llm_calls",
    "planner_calls",
    "planner_generated_tokens",
    "task_count",
    "answer_chars",
    "error",
]


def save_result(result: MatrixResult) -> None:
    rows = []
    for run in result.runs:
        planner = run.outcome.llm_stats.get("planner", (0, 0, 0))
        rows.append(
            {
                "experiment": run.experiment,
                "case": run.case,
                "condition": run.condition,
                "mode": run.mode,
                "repeat_index": run.repeat_index,
                "warmup": run.warmup,
                "run_id": run.outcome.run_id,
                "timestamp": round(run.outcome.started_at, 3),
                "prompt_hash": run.outcome.prompt_hash,
                "success": run.outcome.success,
                "pass_flag": run.pass_flag,
                "complete": run.completeness.complete,
                "truncated": run.outcome.truncated,
                "validator": run.validator,
                "missing_clauses": " | ".join(run.completeness.missing),
                "duration_seconds": run.outcome.metrics.duration_seconds,
                "gpu_energy_joules": run.outcome.metrics.gpu_energy_joules,
                "net_gpu_energy_joules": run.net_gpu_energy_joules,
                "net_cpu_energy_joules": run.net_cpu_energy_joules,
                "peak_used_vram_mb": run.outcome.metrics.peak_used_vram_mb,
                "mean_gpu_util_pct": run.outcome.metrics.average_gpu_util_pct,
                "input_tokens": run.outcome.input_tokens,
                "output_tokens": run.outcome.output_tokens,
                "llm_calls": run.outcome.llm_calls,
                "planner_calls": planner[0],
                "planner_generated_tokens": planner[2],
                "task_count": run.outcome.task_count,
                "answer_chars": len(run.outcome.answer),
                "error": run.outcome.error,
            }
        )
    if not rows:
        return
    EXPERIMENTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    new_file = (
        not EXPERIMENTS_CSV.exists() or EXPERIMENTS_CSV.stat().st_size == 0
    )
    with EXPERIMENTS_CSV.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=EXPERIMENT_RUN_FIELDS, extrasaction="ignore"
        )
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def format_result(result: MatrixResult) -> str:
    lines = [f"\n[{result.experiment}]"]
    for key, summary in result.summaries.items():
        medians = summary.medians
        validator = (
            f" valid={summary.validator_rate:.0%}"
            if summary.validator_rate is not None
            else ""
        )
        lines.append(
            f"  {summary.case:<12} {summary.condition:<18} "
            f"pass={summary.passes}/{summary.runs} ({summary.pass_rate:.0%})"
            f"{validator} "
            f"wall={_fmt(medians.get('duration_seconds'))}s "
            f"GPU={_fmt(medians.get('net_gpu_energy_joules'))}J "
            f"tokens={_fmt(medians.get('input_tokens'))}/"
            f"{_fmt(medians.get('output_tokens'))} "
            f"calls={_fmt(medians.get('llm_calls'))} "
            f"planner_calls={_fmt(medians.get('planner_calls'))} "
            f"planner_tokens={_fmt(medians.get('planner_generated_tokens'))} "
            f"chars={_fmt(medians.get('answer_chars'))}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--experiments", default="s8.1,s8.2,s7.1,s10.1,s4.4"
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--idle-seconds", type=float, default=30.0)
    parser.add_argument("--no-calibrate", action="store_true")
    parser.add_argument("--no-persist", action="store_true")
    parser.add_argument("--cases", default=None, help="comma-separated case filter")
    args = parser.parse_args(argv)

    selected = [
        item.strip().lower()
        for item in args.experiments.split(",")
        if item.strip()
    ]
    unknown = [item for item in selected if item not in EXPERIMENTS]
    if unknown:
        print(f"Unknown experiment(s): {', '.join(unknown)}")
        return 1

    idle = measure_idle_baseline(args.idle_seconds)
    if not args.no_calibrate:
        model = calibrate_energy_cost_model()
        print(
            "Cost model: prefill="
            f"{model.prefill_j_per_token:.4f} J/token, decode="
            f"{model.decode_j_per_token:.4f} J/token "
            f"(calibrated={model.calibrated})"
        )
    for experiment in selected:
        spec = EXPERIMENTS[experiment]
        print(f"Running {experiment.upper()} {spec.title} ...")
        result = run_matrix(
            experiment,
            spec,
            repeats=args.repeats,
            warmup=args.warmup,
            idle=idle,
            persist=not args.no_persist,
            cases=(
                [item.strip() for item in args.cases.split(",") if item.strip()]
                if args.cases
                else None
            ),
        )
        print(format_result(result))
    if not args.no_persist:
        print(f"\nRows appended to {EXPERIMENTS_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

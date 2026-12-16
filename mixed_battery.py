"""Mixed-intent efficiency battery: stage-level LLM call counts and timings.

Runs the mixed_intent fixtures from classifier/data/evaluation.jsonl through
run_pipeline with instrumented stage counters, printing per-prompt call counts
and a cross-prompt aggregate. Requires the API server to be up (generation and
token counting are HTTP clients to it).
"""
from __future__ import annotations

import time
from collections import Counter

import pipeline

MIXED_PROMPTS = [
    "Summarize the incident report and also write a Python check for the failing endpoint.",
    "Extract the action items. Then provide a brief recap of the meeting.",
    "List every error code, and then create a regex that recognizes those codes.",
    "Write a unit test for this function. Additionally, summarize why the original implementation failed.",
    "Give a concise overview of the API proposal; after that, extract all endpoint paths.",
    "Find the customer email addresses. Next, write a script that validates each address.",
    "Implement the missing cache method and also prepare a short explanation of the change.",
    "Summarize the release notes. Then identify every deprecated setting.",
    "Extract the table totals; moreover, write a SQL query that reproduces them.",
    "Create a bash backup command. After that, give a two-sentence summary of what it does.",
    "Give me a story about courage and extract its main lessons.",
]


def main() -> None:
    stage_calls: Counter = Counter()
    stage_seconds: dict[str, float] = {}
    rows: list[dict] = []

    def timed(name: str):
        def decorator(fn):
            def wrapper(*args, **kwargs):
                start = time.perf_counter()
                out = fn(*args, **kwargs)
                stage_calls[name] += 1
                stage_seconds[name] = stage_seconds.get(name, 0.0) + (time.perf_counter() - start)
                return out

            return wrapper

        return decorator

    pipeline.classify = timed("classify")(pipeline.classify)
    pipeline.decompose = timed("plan")(pipeline.decompose)
    pipeline.count_int8_tokens = timed("token_count")(pipeline.count_int8_tokens)

    def make_gen_wrapper(engine: str):
        orig = pipeline.generate_int8 if engine == "INT8" else pipeline.generate_int4

        def wrapper(prompt, **kwargs):
            start = time.perf_counter()
            out = orig(prompt, **kwargs)
            purpose = kwargs.get("purpose", "execution")
            key = f"gen:{engine}:{purpose}"
            stage_calls[key] += 1
            stage_seconds[key] = stage_seconds.get(key, 0.0) + (time.perf_counter() - start)
            return out

        return wrapper

    pipeline.generate_int8 = make_gen_wrapper("INT8")
    pipeline.generate_int4 = make_gen_wrapper("INT4")

    for index, prompt in enumerate(MIXED_PROMPTS, start=1):
        stage_calls.clear()
        stage_seconds.clear()
        started = time.perf_counter()
        error = ""
        task_count = 0
        synthesis_rounds = 0
        task_engines: dict[str, int] = {}
        task_resolved: dict[str, str] = {}
        answer_chars = 0
        aggregate = ""
        try:
            result = pipeline.run_pipeline(prompt, pipeline_id=f"mix_{index:03d}")
            task_count = len(result.task_results)
            synthesis_rounds = result.synthesis_rounds
            answer_chars = len(result.final_answer)
            aggregate = result.classification.aggregate_label
            for task in result.task_results:
                task_engines[task.engine] = task_engines.get(task.engine, 0) + 1
                task_resolved[task.node_id] = task.resolved_via
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
        duration = time.perf_counter() - started

        print(f"\n### mix_{index:03d} | aggregate={aggregate} | tasks={task_count} | synth_rounds={synthesis_rounds}")
        print(f"prompt: {prompt}")
        for key in sorted(stage_calls):
            print(f"  {key} | calls={stage_calls[key]} | seconds={stage_seconds.get(key, 0.0):.2f}")
        print(f"  run_duration: {duration:.2f}s | error: {error or 'none'}")
        if task_engines:
            print(f"  task_engines: {task_engines}")
            print(f"  task_resolved: {task_resolved}")
        if answer_chars:
            print(f"  answer_chars: {answer_chars}")

        rows.append(
            {
                "index": index,
                "prompt": prompt,
                "error": error,
                "tasks": task_count,
                "synthesis_rounds": synthesis_rounds,
                "duration": duration,
                "stages": dict(stage_calls),
                "seconds": dict(stage_seconds),
            }
        )

    print("\n================ MIXED INTENT BATTERY SUMMARY ================")
    totals: Counter = Counter()
    total_seconds: dict[str, float] = {}
    for row in rows:
        for key, count in row["stages"].items():
            totals[key] += count
        for key, seconds in row["seconds"].items():
            total_seconds[key] = total_seconds.get(key, 0.0) + seconds

    n = len(rows)
    print(f"prompts_run={n}")
    for key in sorted(totals):
        print(f"  {key}: calls_total={totals[key]} calls_mean={totals[key] / n:.2f} seconds_mean={total_seconds.get(key, 0.0) / n:.2f}")
    failed = [row for row in rows if row["error"]]
    print(f"failed={len(failed)}")
    for row in failed:
        print(f"  mix_{row['index']:03d} | {row['error']}")


if __name__ == "__main__":
    main()

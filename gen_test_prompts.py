"""Generate synthetic test prompts (mixed log-analysis requests).

Used by S10.1: the same mixed prompt at 40 / 110 / 200 / 300 log lines, so
Normal INT8 and middleware concatenation are compared on identical input.

Usage:
    python gen_test_prompts.py --lines 110
"""

from __future__ import annotations

import argparse
import random

_STATUSES = (200, 200, 404, 502, 500, 200, 502, 301)
_MESSAGES = (
    "upstream timeout talking to orders",
    "missing page requested",
    "gateway returned bad response",
    "database pool exhausted",
    "cache miss served from origin",
    "client disconnected early",
)
_PATHS = ("/api/orders", "/api/users", "/health", "/checkout", "/search")


def log_lines(count: int, seed: int | None = None) -> str:
    if seed is None:
        lines = []
        for index in range(count):
            status = _STATUSES[index % len(_STATUSES)]
            message = _MESSAGES[index % len(_MESSAGES)]
            path = _PATHS[index % len(_PATHS)]
            level = "ERROR" if status >= 500 else "WARN" if status >= 400 else "INFO"
            lines.append(
                f"2024-06-15T13:{index % 60:02d}:{index % 60:02d}Z {level} "
                f"status={status} path={path} user={1000 + index} msg=\"{message}\""
            )
        return "\n".join(lines)

    rng = random.Random(seed)
    statuses = list(_STATUSES)
    messages = list(_MESSAGES)
    paths = list(_PATHS)
    rng.shuffle(statuses)
    rng.shuffle(messages)
    rng.shuffle(paths)
    # Give one non-first message a clear majority weight among error lines so
    # different seeds pick different winners rather than guessing line 0.
    msg_weights = [1 + rng.randint(0, 2) for _ in messages]
    winner_idx = rng.randrange(1, len(messages))
    msg_weights[winner_idx] += 6
    status_weights = [1 + rng.randint(0, 3) for _ in statuses]
    lines = []
    for index in range(count):
        status = rng.choices(statuses, weights=status_weights, k=1)[0]
        message = messages[0] if index == 0 else rng.choices(messages, weights=msg_weights, k=1)[0]
        path = rng.choice(paths)
        level = "ERROR" if status >= 500 else "WARN" if status >= 400 else "INFO"
        lines.append(
            f"2024-06-15T13:{index % 60:02d}:{index % 60:02d}Z {level} "
            f"status={status} path={path} user={1000 + index} msg=\"{message}\""
        )
    return "\n".join(lines)


def mixed_prompt(lines: int, seed: int | None = None) -> str:
    return (
        "Analyze this log:\n"
        f"{log_lines(lines, seed=seed)}\n\n"
        "Count the HTTP status codes, list the most frequent error message, "
        "and summarize the incident."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lines", type=int, required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    print(mixed_prompt(args.lines, seed=args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

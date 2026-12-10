"""Generate synthetic test prompts (mixed log-analysis requests).

Used by S10.1: the same mixed prompt at 40 / 110 / 200 / 300 log lines, so
Normal INT8 and middleware concatenation are compared on identical input.

Usage:
    python gen_test_prompts.py --lines 110
"""

from __future__ import annotations

import argparse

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


def log_lines(count: int) -> str:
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


def mixed_prompt(lines: int) -> str:
    return (
        "Analyze this log:\n"
        f"{log_lines(lines)}\n\n"
        "Count the HTTP status codes, list the most frequent error message, "
        "and summarize the incident."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lines", type=int, required=True)
    args = parser.parse_args(argv)
    print(mixed_prompt(args.lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

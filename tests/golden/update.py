"""Deliberately refresh tests/golden/expected.json with an audit reason.

Usage:
    python tests/golden/update.py --reason "initial baseline on test-v2"
    python tests/golden/update.py --reason "enable ROUGE_FIX_SEGMENTATION" --section expected_to_change --use-current-env
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

GOLDEN_DIR = Path(__file__).resolve().parent
ROOT = GOLDEN_DIR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.golden.runner import run_all

EXPECTED_PATH = GOLDEN_DIR / "expected.json"


def _commit_hash() -> str:
    return (
        subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT)
        .decode()
        .strip()
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh tests/golden/expected.json")
    parser.add_argument("--reason", required=True, help="Why the golden file is being updated")
    parser.add_argument(
        "--section",
        choices=("all", "frozen", "expected_to_change"),
        default="all",
        help="Which section to refresh",
    )
    parser.add_argument(
        "--use-current-env",
        action="store_true",
        help="Run with current env flags instead of forcing all flags OFF",
    )
    args = parser.parse_args(argv)

    fresh = run_all(enforce_flags_off=not args.use_current_env)
    if args.section != "all" and EXPECTED_PATH.exists():
        existing = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
        existing[args.section] = fresh[args.section]
        payload = existing
    else:
        payload = fresh

    payload["_meta"] = {
        "reason": args.reason,
        "commit": _commit_hash(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "flags_off": not args.use_current_env,
        "prompt_count": len(payload["frozen"]) + len(payload["expected_to_change"]),
    }

    EXPECTED_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Updated {EXPECTED_PATH} ({payload['_meta']['prompt_count']} prompts, "
        f"commit={payload['_meta']['commit']}, reason={args.reason!r})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

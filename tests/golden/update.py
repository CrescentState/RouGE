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
    parser.add_argument(
        "--out",
        default=str(EXPECTED_PATH),
        help="Output JSON path (defaults to expected.json)",
    )
    parser.add_argument(
        "--allow-list",
        nargs="*",
        default=None,
        help="Optional subset of prompt IDs to write (used for expected_flags_on.json)",
    )
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = GOLDEN_DIR / out_path

    fresh = run_all(enforce_flags_off=not args.use_current_env)
    if args.allow_list is not None:
        allow = set(args.allow_list)
        payload = {
            "frozen": {k: v for k, v in fresh["frozen"].items() if k in allow},
            "expected_to_change": {
                k: v for k, v in fresh["expected_to_change"].items() if k in allow
            },
        }
    elif args.section != "all" and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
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

    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Updated {out_path} ({payload['_meta']['prompt_count']} prompts, "
        f"commit={payload['_meta']['commit']}, reason={args.reason!r})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

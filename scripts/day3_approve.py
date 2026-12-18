"""Day 3: keep only the questions you approved.

    python -m scripts.day3_approve
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from core.gate import read_approved

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", default=str(ROOT / "results" / "day3_candidates.csv"))
    parser.add_argument("--out", default=str(ROOT / "gold" / "generated_questions.json"))
    args = parser.parse_args(argv)

    items, stats = read_approved(args.candidates)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"approved {stats['approved']}   rejected {stats['rejected']}   not reviewed {stats['unreviewed']}")
    print(f"written to {args.out}")
    if stats["unreviewed"]:
        print("Rows left blank were NOT approved. Type yes or no in every row if you want them decided.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

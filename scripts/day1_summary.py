"""Score the Day 1 language check after you have reviewed the CSV.

A judge verdict counts as correct if it agreed with the rule check, or if you marked it
`yes` in the judge_correct column. A language passes if at least 80% of its questions
are correct. The 80% is my proposal for the Day 1 go/no-go, not a standard.

Run:   python -m scripts.day1_summary results/day1_language_check.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

THRESHOLD = 0.8
LANGUAGE_ORDER = ("en", "hi", "kn")


def score(rows: list) -> dict:
    """Return per-language numbers from the reviewed CSV rows."""
    result = {}
    for lang in LANGUAGE_ORDER:
        subset = [r for r in rows if r["language"] == lang]
        if not subset:
            continue
        good, unreviewed = 0, []
        for r in subset:
            if r["agree"] == "yes":
                good += 1
                continue
            mark = r["judge_correct"].strip().lower()
            if mark in ("yes", "y"):
                good += 1
            elif mark not in ("no", "n"):
                unreviewed.append(r["id"])
        bot_ok = sum(r["rule_verdict"] in ("correct_answer", "correct_decline") for r in subset)
        result[lang] = {
            "n": len(subset), "good": good, "unreviewed": unreviewed, "bot_ok": bot_ok,
            "accuracy": good / len(subset),
        }
    return result


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2:
        print("usage: python -m scripts.day1_summary results/day1_language_check.csv")
        return 2
    with Path(sys.argv[1]).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    scores = score(rows)
    print("=== Day 1 go/no-go ===")
    for lang, s in scores.items():
        verdict = "PASS" if s["accuracy"] >= THRESHOLD and not s["unreviewed"] else "NOT YET"
        print(f"[{lang}] judge correct on {s['good']}/{s['n']} ({s['accuracy']:.0%})  ->  {verdict}")
        print(f"      your bot behaved as expected on {s['bot_ok']}/{s['n']}")
        if s["unreviewed"]:
            print(f"      still to review: {', '.join(s['unreviewed'])}")
    print("\nHow to read this:")
    print("- A language that PASSES stays in the plan.")
    print("- A language below 80% is dropped from the main plan, Kannada first.")
    print("- A big gap between your bot's English and Hindi/Kannada numbers is the finding "
          "AgentProof is built to expose, not a problem with AgentProof.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

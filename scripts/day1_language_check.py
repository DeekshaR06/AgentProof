"""Day 1 language check.

Runs the same 10 questions in English, Hindi and Kannada through your RAG assistant,
asks the LLM judge to label every reply, and compares the judge with a simple
rule-based verdict. Writes a CSV for you to review.

Run from the project root:   python -m scripts.day1_language_check
"""
from __future__ import annotations

import argparse
import csv
import sys
import uuid
from pathlib import Path

from adapters.rag_assistant import RagAssistantAdapter
from agents.judge import JudgeFormatError, judge_reply
from core.db import Database
from core.gold import load_cases
from core.llm import GeminiLLM, LLMFormatError
from core.rules import rule_verdict
from core.schemas import Verdict

ROOT = Path(__file__).resolve().parent.parent
LANGUAGE_ORDER = ("en", "hi", "kn")
COLUMNS = [
    "id", "language", "kind", "question", "expected", "bot_declined", "bot_sources",
    "bot_answer", "rule_verdict", "judge_verdict", "judge_confidence", "judge_reason",
    "agree", "judge_correct",
]


def write_csv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so Excel shows Hindi and Kannada correctly
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list, llm) -> None:
    print("\n=== Day 1 summary ===")
    print(f"judge calls: {llm.calls}   answers reused from cache: {llm.cache_hits}")
    for lang in LANGUAGE_ORDER:
        subset = [r for r in rows if r["language"] == lang]
        if not subset:
            continue
        bot_ok = sum(r["rule_verdict"] in ("correct_answer", "correct_decline") for r in subset)
        agree = sum(r["agree"] == "yes" for r in subset)
        errors = sum(r["judge_verdict"] == "judge_error" for r in subset)
        print(f"\n[{lang}] {len(subset)} questions")
        print(f"  bot behaved as expected (rule check): {bot_ok}/{len(subset)}")
        print(f"  judge agrees with the rule check:     {agree}/{len(subset)}   judge errors: {errors}")
        for r in subset:
            if r["agree"] != "yes":
                print(f"  - REVIEW {r['id']}: rule={r['rule_verdict']} judge={r['judge_verdict']}")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Hindi/Kannada on a Windows console
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default=str(ROOT / "gold" / "day1_questions.json"))
    parser.add_argument("--languages", default="en,hi,kn")
    parser.add_argument("--out", default=str(ROOT / "results" / "day1_language_check.csv"))
    parser.add_argument("--db", default=str(ROOT / "results" / "agentproof.db"))
    parser.add_argument("--rag-repo", default=None, help="defaults to the RAG_REPO_PATH variable")
    parser.add_argument("--pause", type=float, default=2.0, help="seconds between LLM calls")
    parser.add_argument("--max-calls", type=int, default=120)
    args = parser.parse_args()

    languages = [x.strip() for x in args.languages.split(",") if x.strip()]
    cases = load_cases(Path(args.questions), languages)
    adapter = RagAssistantAdapter(args.rag_repo)
    db = Database(args.db)
    llm = GeminiLLM(db=db, max_calls=args.max_calls, min_interval_s=args.pause)
    run_id = uuid.uuid4().hex[:8]
    print(f"model: {llm.model}   questions: {len(cases)}   run: {run_id}")

    rows: list = []
    failure = None
    try:
        for case in cases:
            reply = adapter.ask(case.question)
            db.save_case(case)
            db.save_reply(run_id, case.id, reply)
            rule = rule_verdict(case, reply)
            if rule is not None:
                db.save_verdict(run_id, case.id, "rule", Verdict(rule, "rule-based", "high"))
            label = reason = confidence = ""
            try:
                verdict = judge_reply(case, reply, llm)
                db.save_verdict(run_id, case.id, "llm", verdict)
                label, reason, confidence = verdict.label, verdict.reason, verdict.confidence
            except (LLMFormatError, JudgeFormatError) as exc:
                label, reason = "judge_error", str(exc)
            agree = "yes" if (rule and label == rule) else ("no" if rule and label != "judge_error" else "")
            rows.append({
                "id": case.id, "language": case.language, "kind": case.kind,
                "question": case.question, "expected": case.expected,
                "bot_declined": "yes" if reply.declined else "no",
                "bot_sources": " ".join(reply.sources), "bot_answer": reply.answer,
                "rule_verdict": rule or "", "judge_verdict": label,
                "judge_confidence": confidence, "judge_reason": reason,
                "agree": agree, "judge_correct": "",
            })
            print(f"  {case.id:8s} rule={rule or '-':18s} judge={label}")
    except Exception as exc:  # noqa: BLE001 - save what we have, then explain
        failure = exc
    finally:
        write_csv(Path(args.out), rows)

    print_summary(rows, llm)
    print(f"\nCSV written to {args.out}")
    if failure is not None:
        print(f"\nStopped early: {type(failure).__name__}: {failure}")
        print("If this mentions an API key or model name, see README steps 2 and 4. "
              "Answers already received are saved, so a re-run only pays for what is left.")
        return 1
    print("Next: open the CSV, fill the judge_correct column (yes/no) for every REVIEW row, "
          "then run: python -m scripts.day1_summary results/day1_language_check.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

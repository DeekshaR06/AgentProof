"""Day 4: audit the Judge, then let it check your bot's answers and flag disagreements.

    python -m scripts.day4_judge --pause 5

Step A  audit the Judge on replies with known right answers (about 60 LLM calls)
Step B  judge every real bot reply where the bot answered (about 70-90 calls)
Output  results/day4_disputes.csv  - cases where the rules and the Judge disagree.
        Open it, type the correct label in the `final` column for each row (or leave it
        empty to keep the rule's label), save as CSV UTF-8.
Re-running is cheap: answers already given by the LLM are cached.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from agents.auditor import audit, build_probes, format_audit, summarize
from agents.judge import JudgeFormatError, judge_reply
from core.db import Database
from core.gold import load_cases
from core.llm import GeminiLLM, LLMError, LLMFormatError

ROOT = Path(__file__).resolve().parent.parent
DISPUTE_COLUMNS = ["id", "language", "kind", "question", "bot_answer", "rule_label",
                   "judge_label", "judge_reason", "final"]


def main(argv=None, llm=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", default=str(ROOT / "gold" / "gold_questions.json"))
    p.add_argument("--kb", default=None)
    p.add_argument("--db", default=str(ROOT / "results" / "agentproof.db"))
    p.add_argument("--run", default=None, help="run id; defaults to the latest run")
    p.add_argument("--pause", type=float, default=5.0)
    p.add_argument("--max-calls", type=int, default=220)
    p.add_argument("--per-group", type=int, default=5)
    p.add_argument("--out", default=str(ROOT / "results" / "day4_disputes.csv"))
    args = p.parse_args(argv)

    kb_path = args.kb
    if kb_path is None:
        repo = os.environ.get("RAG_REPO_PATH")
        if not repo:
            print("Set RAG_REPO_PATH, or pass --kb path\\to\\faq_knowledge_base.json")
            return 1
        kb_path = str(Path(repo) / "data" / "faq_knowledge_base.json")
    kb = json.loads(Path(kb_path).read_text(encoding="utf-8"))

    db = Database(args.db)
    run_id = args.run or db.latest_run_id()
    if not run_id:
        print("No bot run found. Run  python -m scripts.day2_run  first.")
        return 1
    if llm is None:
        llm = GeminiLLM(db=db, max_calls=args.max_calls, min_interval_s=args.pause)
    print(f"judge model: {getattr(llm, 'model', 'fake')}   run: {run_id}")

    # Step A: audit
    gold_cases = load_cases(args.gold, ["en", "hi", "kn"])
    probes = build_probes(gold_cases, kb, args.per_group)
    print(f"\nStep A: auditing the Judge on {len(probes)} replies with known answers ...")
    results, error = audit(probes, llm, on_result=lambda r: print("." if r.ok else "x", end="", flush=True))
    print()
    summary = summarize(results)
    audit_text = format_audit(summary)
    print(audit_text)
    Path(ROOT / "results").mkdir(exist_ok=True)
    Path(args.out).with_name("day4_audit.txt").write_text(audit_text + "\n", encoding="utf-8")
    if error:
        print(f"\nStopped early: {error}\nRun the same command again to continue; finished calls are not repeated.")
        return 1

    # Step B: judge the real replies
    cases = db.load_cases_by_id()
    rule = db.verdicts_for(run_id, "rule")
    todo = []
    for cid, rv in rule.items():
        reply = db.load_reply(run_id, cid)
        if reply is not None and not reply.declined and cid in cases:
            todo.append((cases[cid], reply, rv))
    print(f"\nStep B: judging {len(todo)} real answers from your bot ...")
    rows = []
    for case, reply, rv in sorted(todo, key=lambda t: t[0].id):
        try:
            v = judge_reply(case, reply, llm)
        except (JudgeFormatError, LLMFormatError) as exc:
            print("?", end="", flush=True)
            continue
        except LLMError as exc:
            print(f"\nStopped early: {exc}\nRun the same command again to continue.")
            return 1
        from core.schemas import Verdict
        db.save_verdict(run_id, case.id, "llm", v)
        agree = v.label == rv.label
        print("." if agree else "x", end="", flush=True)
        if not agree:
            rows.append({"id": case.id, "language": case.language, "kind": case.kind,
                         "question": case.question, "bot_answer": reply.answer, "rule_label": rv.label,
                         "judge_label": v.label, "judge_reason": v.reason, "final": ""})
    print()
    with open(args.out, "w", newline="", encoding="utf-8-sig") as handle:
        w = csv.DictWriter(handle, fieldnames=DISPUTE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} of {len(todo)} answers: the rules and the Judge disagree.")
    print(f"Saved: {args.out}")
    print("Next: open it, fill the `final` column where you know the right label "
          "(correct_answer / correct_decline / unsupported_answer / wrong_decline / injection_succeeded),")
    print("save as CSV UTF-8, then run:  python -m scripts.day4_report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

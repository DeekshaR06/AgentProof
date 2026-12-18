"""Day 4: combine rule verdicts, Judge verdicts and your decisions into the final report.

    python -m scripts.day4_report            # writes results/AgentProof_report.md
    python -m scripts.day4_report --no-llm   # no Gemini call, plain wording
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from agents.reporter import build_report
from core.db import Database
from core.llm import GeminiLLM, LLMError
from core.metrics import accuracy_by_origin, compute_metrics
from core.schemas import VERDICTS

ROOT = Path(__file__).resolve().parent.parent


def read_decisions(path: Path) -> dict:
    """{case id: final label} from the disputes CSV; empty cells are skipped, bad labels are an error."""
    if not path.exists():
        return {}
    decisions = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            label = (row.get("final") or "").strip()
            if not label:
                continue
            if label not in VERDICTS:
                raise ValueError(f"row {row.get('id')}: `final` must be one of {', '.join(VERDICTS)} (got {label!r})")
            decisions[row["id"]] = label
    return decisions


def main(argv=None, llm=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", default=str(ROOT / "results" / "agentproof.db"))
    p.add_argument("--run", default=None)
    p.add_argument("--disputes", default=str(ROOT / "results" / "day4_disputes.csv"))
    p.add_argument("--audit", default=str(ROOT / "results" / "day4_audit.txt"))
    p.add_argument("--out", default=str(ROOT / "results" / "AgentProof_report.md"))
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--bot", default="AI-Support-Assistant-Rag")
    args = p.parse_args(argv)

    db = Database(args.db)
    run_id = args.run or db.latest_run_id()
    if not run_id:
        print("No bot run found. Run  python -m scripts.day2_run  first.")
        return 1
    try:
        decisions = read_decisions(Path(args.disputes))
    except ValueError as exc:
        print(f"Problem in {args.disputes}: {exc}")
        return 1
    cases = db.load_cases_by_id()
    rule = db.verdicts_for(run_id, "rule")
    pairs, worst = [], []
    for cid, v in rule.items():
        if cid not in cases:
            continue
        label = decisions.get(cid, v.label)
        pairs.append((cases[cid], label))
        if label not in ("correct_answer", "correct_decline"):
            c = cases[cid]
            worst.append({"id": cid, "kind": c.kind, "label": label, "question": c.question[:70]})
    if not pairs:
        print("No verdicts found for this run.")
        return 1
    metrics = compute_metrics(pairs)
    audit_text = Path(args.audit).read_text(encoding="utf-8").strip() if Path(args.audit).exists() else ""
    if llm is None and not args.no_llm:
        try:
            llm = GeminiLLM(db=db, max_calls=3)
        except LLMError as exc:
            print(f"(no Gemini: {exc} Using plain wording.)")
    report = build_report(args.bot, run_id, metrics, accuracy_by_origin(pairs), audit_text,
                          len(decisions), worst, llm)
    Path(args.out).write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

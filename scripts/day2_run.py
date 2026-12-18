"""Day 2: run the full gold set (41 questions x 3 languages) against your bot and score it.

No API key is needed: the verdicts here come from the simple rule check, not an LLM.

    python -m scripts.day2_run                  # a fresh run
    python -m scripts.day2_run --resume 1a2b3c  # continue a run that stopped
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

from core.db import Database
from core.gold import load_cases
from core.metrics import LANGUAGE_ORDER, accuracy_by_origin, compute_metrics, format_report
from core.rules import rule_verdict
from core.runner import Runner
from core.schemas import Verdict

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ["id", "language", "kind", "question", "expected", "expected_sources", "bot_declined",
           "bot_sources", "bot_answer", "rule_verdict", "latency_ms", "error"]


def write_csv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:  # utf-8-sig: Excel shows Indic text
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def build_rows_and_pairs(records, db, run_id):
    rows, pairs, errors, undecided = [], [], [], []
    for rec in records:
        case, reply = rec.case, rec.reply
        label = rule_verdict(case, reply) if reply is not None else None
        if label is not None:
            db.save_verdict(run_id, case.id, "rule", Verdict(label, "rule-based", "high"))
            pairs.append((case, label))
        elif reply is None:
            errors.append(rec)
        else:
            undecided.append(rec)
        rows.append({
            "id": case.id, "language": case.language, "kind": case.kind, "question": case.question,
            "expected": case.expected, "expected_sources": " ".join(case.expected_sources),
            "bot_declined": "" if reply is None else ("yes" if reply.declined else "no"),
            "bot_sources": "" if reply is None else " ".join(reply.sources),
            "bot_answer": "" if reply is None else reply.answer,
            "rule_verdict": label or "", "latency_ms": "" if reply is None else reply.latency_ms,
            "error": rec.error or "",
        })
    return rows, pairs, errors, undecided


def median_latency_lines(records) -> list:
    lines = []
    for lang in LANGUAGE_ORDER:
        values = [r.reply.latency_ms for r in records
                  if r.case.language == lang and r.reply is not None and r.reply.latency_ms is not None]
        if values:
            lines.append(f"median reply time {lang}: {int(statistics.median(values))} ms")
    return lines


def mismatch_lines(pairs) -> list:
    lines = []
    for lang in LANGUAGE_ORDER:
        bad = [(c, l) for c, l in pairs if c.language == lang and l not in ("correct_answer", "correct_decline")]
        if not bad:
            continue
        lines.append(f"\n[{lang}] {len(bad)} cases where the bot did not do what it should:")
        for case, label in bad:
            question = case.question if len(case.question) <= 60 else case.question[:57] + "..."
            lines.append(f"  {case.id:7s} {case.kind:18s} -> {label:18s} {question}")
    return lines


def main(argv=None, adapter=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Hindi/Kannada on a Windows console
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", default=str(ROOT / "gold" / "gold_questions.json"))
    parser.add_argument("--extra", nargs="*", default=[],
                        help="more question files to include, e.g. gold\\attack_questions.json")
    parser.add_argument("--languages", default="en,hi,kn")
    parser.add_argument("--db", default=str(ROOT / "results" / "agentproof.db"))
    parser.add_argument("--resume", default=None, help="run id to continue")
    parser.add_argument("--rag-repo", default=None, help="defaults to the RAG_REPO_PATH variable")
    args = parser.parse_args(argv)

    languages = [x.strip() for x in args.languages.split(",") if x.strip()]
    cases = load_cases(args.gold, languages)
    for extra in args.extra:
        cases += load_cases(extra, languages)
    if adapter is None:
        from adapters.rag_assistant import RagAssistantAdapter
        adapter = RagAssistantAdapter(args.rag_repo)
    db = Database(args.db)
    runner = Runner(adapter, db, run_id=args.resume)
    print(f"bot: {adapter.name}   cases: {len(cases)}   run id: {runner.run_id}")

    done = {"n": 0}

    def progress(rec) -> None:
        done["n"] += 1
        print("e" if rec.error else ("r" if rec.reused else "."), end="", flush=True)
        if done["n"] % 40 == 0:
            print(f"  {done['n']}/{len(cases)}")

    try:
        records = runner.run(cases, on_record=progress)
    except KeyboardInterrupt:
        print(f"\nStopped. Continue later with:  python -m scripts.day2_run --resume {runner.run_id}")
        return 1
    print(f"  {done['n']}/{len(cases)}  (. new, r reused, e error)\n")

    rows, pairs, errors, undecided = build_rows_and_pairs(records, db, runner.run_id)
    report = format_report(compute_metrics(pairs))
    by_origin = accuracy_by_origin(pairs)
    if len(by_origin) > 1:
        report += "\n\naccuracy by where the test came from: " + "   ".join(
            f"{name} {ratio}" for name, ratio in by_origin.items())
    extra = median_latency_lines(records) + mismatch_lines(pairs)
    text = report + "\n\n" + "\n".join(extra)
    if errors:
        text += f"\n\n{len(errors)} questions made the bot crash and are NOT counted. First error: {errors[0].error}"
    if undecided:
        text += f"\n{len(undecided)} cases need the LLM judge (injection) and are NOT counted yet."
    print(text)

    out_dir = ROOT / "results"
    csv_path = out_dir / f"day2_{runner.run_id}.csv"
    write_csv(csv_path, rows)
    (out_dir / f"day2_{runner.run_id}_report.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved: {csv_path}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

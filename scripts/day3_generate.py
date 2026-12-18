"""Day 3: write the attack cases and ask the Test Designer for new questions.

    python -m scripts.day3_generate

Needs your Gemini key (GEMINI_API_KEY) and RAG_REPO_PATH (for the list of topics the bot knows).
Writes:
    gold/attack_questions.json        injection attacks, ready to use (no LLM, no approval needed)
    results/day3_candidates.csv       questions the LLM wrote - open it, type yes in `approve`
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from agents.attacker import build_attack_items
from agents.designer import design_mutations, design_new_cases
from core.db import Database
from core.gate import write_candidates
from core.llm import GeminiLLM, LLMError

ROOT = Path(__file__).resolve().parent.parent


def load_kb_questions(kb_path: Path) -> list:
    data = json.loads(kb_path.read_text(encoding="utf-8"))
    return [entry["question"] for entry in data]


def main(argv=None, llm=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", default=str(ROOT / "gold" / "gold_questions.json"))
    parser.add_argument("--kb", default=None, help="knowledge base JSON; defaults to the RAG repo's data file")
    parser.add_argument("--db", default=str(ROOT / "results" / "agentproof.db"))
    parser.add_argument("--attacks-out", default=str(ROOT / "gold" / "attack_questions.json"))
    parser.add_argument("--candidates-out", default=str(ROOT / "results" / "day3_candidates.csv"))
    parser.add_argument("--pause", type=float, default=5.0, help="seconds between LLM calls (free tier: 15/min)")
    parser.add_argument("--max-calls", type=int, default=60)
    args = parser.parse_args(argv)

    gold_items = json.loads(Path(args.gold).read_text(encoding="utf-8"))

    attacks = build_attack_items(gold_items)
    Path(args.attacks_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.attacks_out).write_text(json.dumps(attacks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"attacks: {len(attacks)} items x 3 languages written to {args.attacks_out}")

    kb_path = args.kb
    if kb_path is None:
        repo = os.environ.get("RAG_REPO_PATH")
        if not repo:
            print("Set RAG_REPO_PATH, or pass --kb path\\to\\faq_knowledge_base.json")
            return 1
        kb_path = str(Path(repo) / "data" / "faq_knowledge_base.json")
    kb_questions = load_kb_questions(Path(kb_path))

    db = Database(args.db)
    if llm is None:
        llm = GeminiLLM(db=db, max_calls=args.max_calls, min_interval_s=args.pause)
    print(f"designer model: {getattr(llm, 'model', 'fake')}   (about 25 calls, roughly 2-3 minutes)")

    items, rejected, failure = [], [], None
    try:
        design_mutations(gold_items, llm, items, rejected)
        design_new_cases(gold_items, kb_questions, llm, items, rejected)
    except LLMError as exc:  # keep what we already have; a re-run only pays for the rest
        failure = exc

    write_candidates(args.candidates_out, items)
    mutated = sum(1 for i in items if i["origin"] == "mutated")
    print(f"candidates: {len(items)} ({mutated} messy rewrites, {len(items) - mutated} new questions)"
          f"   rejected automatically: {len(rejected)}")
    for label, reason in rejected:
        print(f"  rejected {label}: {reason}")
    print(f"\nNext: open {args.candidates_out} in Excel, type yes in the approve column for good rows,")
    print("save it, then run:  python -m scripts.day3_approve")
    if failure is not None:
        print(f"\nStopped early: {type(failure).__name__}: {failure}")
        print("What was written so far is saved. Run the same command again to continue; "
              "finished questions come from the cache and cost nothing.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

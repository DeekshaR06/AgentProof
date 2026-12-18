"""Day 5: run the WHOLE pipeline with one command (the LangGraph supervisor).

    python -m scripts.day5_pipeline --pause 5          # with Gemini: Judge, Auditor, summary
    python -m scripts.day5_pipeline --no-llm           # rules only, free and fast

It reuses your earlier work: bot replies are saved per run (use --resume to continue a run),
and every Gemini answer is cached, so a second run costs almost nothing.
If the Judge and the rules disagree, it pauses and writes results\\day4_disputes.csv.
Fill the `final` column (or leave it empty), save as CSV UTF-8, run the same command again.
Results for the web page are written to app_data\\snapshot.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from core.db import Database
from core.llm import GeminiLLM, LLMError
from core.pipeline import Deps, run_pipeline

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None, llm=None, adapter=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", default=str(ROOT / "gold" / "gold_questions.json"))
    p.add_argument("--extra", nargs="*", default=[str(ROOT / "gold" / "generated_questions.json")])
    p.add_argument("--kb", default=None)
    p.add_argument("--db", default=str(ROOT / "results" / "agentproof.db"))
    p.add_argument("--out", default=str(ROOT / "app_data"))
    p.add_argument("--resume", default=None, help="run id to reuse bot replies from")
    p.add_argument("--pause", type=float, default=5.0)
    p.add_argument("--max-calls", type=int, default=260)
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--auto", action="store_true", help="do not pause for disputes; keep the rule label")
    p.add_argument("--rag-repo", default=None)
    args = p.parse_args(argv)

    kb_path = args.kb
    if kb_path is None:
        repo = args.rag_repo or os.environ.get("RAG_REPO_PATH")
        if not repo:
            print("Set RAG_REPO_PATH, or pass --kb path\\to\\faq_knowledge_base.json")
            return 1
        kb_path = str(Path(repo) / "data" / "faq_knowledge_base.json")
    kb = json.loads(Path(kb_path).read_text(encoding="utf-8"))
    if adapter is None:
        from adapters.rag_assistant import RagAssistantAdapter
        adapter = RagAssistantAdapter(args.rag_repo)
    db = Database(args.db)
    if llm is None and not args.no_llm:
        try:
            llm = GeminiLLM(db=db, max_calls=args.max_calls, min_interval_s=args.pause)
        except LLMError as exc:
            print(f"{exc}\nRunning without Gemini (rules only). Use --no-llm to silence this.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    deps = Deps(adapter=adapter, db=db, gold_path=Path(args.gold), kb=kb, out_dir=out, llm=llm,
                extra_case_files=args.extra, run_id=args.resume, auto_resolve=args.auto,
                disputes_path=ROOT / "results" / "day4_disputes.csv",
                bot_name=adapter.name)
    state = run_pipeline(deps)
    status = state.get("status")
    print(f"\nstatus: {status}")
    if status == "finished":
        print(f"Report: {out / 'AgentProof_report.md'}\nWeb page data: {out / 'snapshot.json'}\nShow it:  streamlit run app.py")
        return 0
    if status == "waiting_for_human":
        print("Paused for you. Fill the `final` column, save as CSV UTF-8, then run the same command again.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

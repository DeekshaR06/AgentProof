"""Studio: test ANY customer-support bot from its own FAQ.

  1. load_kb          read the company's FAQ (question + answer rows)
  2. generate_items   Test Designer + Attacker write tests in English, Hindi and Kannada
  3. (the human approves or edits the generated questions, in the web page)
  4. run_studio       the LangGraph supervisor asks the bot, judges every reply, audits the Judge,
                      and writes the report
"""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path

from adapters.generic import RepliesAdapter
from agents.attacker import build_attack_items
from agents.designer import GENERIC_ITEMS, design_kb_cases, design_new_cases
from core.db import Database
from core.gold import cases_from_items
from core.pipeline import Deps, run_pipeline

LANGS = ("en", "hi", "kn")


class KBError(ValueError):
    """The FAQ file could not be understood."""


def load_kb(data: bytes, filename: str = "faq.json") -> list:
    """Parse a CSV or JSON FAQ into [{id, question, answer}]. Columns: question, answer (id optional)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise KBError("The file is not UTF-8 text. In Excel use Save As > CSV UTF-8.") from exc
    rows = []
    if filename.lower().endswith(".json") or text.lstrip().startswith(("[", "{")):
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise KBError(f"The JSON file is not valid: {exc}") from exc
        if isinstance(raw, dict):
            raw = raw.get("faqs") or raw.get("items") or raw.get("data") or []
        if not isinstance(raw, list):
            raise KBError("The JSON should be a list of {question, answer} objects.")
        rows = [r for r in raw if isinstance(r, dict)]
    else:
        rows = list(csv.DictReader(io.StringIO(text)))
    kb = []
    for i, r in enumerate(rows, 1):
        low = {str(k).strip().lower(): v for k, v in r.items() if k is not None}
        q = str(low.get("question") or low.get("q") or "").strip()
        a = str(low.get("answer") or low.get("a") or "").strip()
        if not q or not a:
            continue
        kb.append({"id": str(low.get("id") or f"faq_{i:03d}").strip(), "question": q, "answer": a})
    ids = [e["id"] for e in kb]
    if len(ids) != len(set(ids)):
        for i, e in enumerate(kb, 1):
            e["id"] = f"faq_{i:03d}"
    if len(kb) < 3:
        raise KBError("Found fewer than 3 usable rows. The file needs the columns: question, answer.")
    return kb


def pick_topics(kb: list, n: int) -> list:
    """n entries spread evenly through the FAQ."""
    n = max(1, min(n, len(kb)))
    return [kb[int(i * len(kb) / n)] for i in range(n)]


def generate_items(kb, llm, n_topics=6, n_new=6, attacks=True,
                   bot_description="a customer-support bot", log=print) -> tuple:
    """Return (items, rejected). Items are test questions in en/hi/kn, ready for human approval."""
    items, rejected = [], []
    topics = pick_topics(kb, n_topics)
    log(f"Test Designer: writing {len(topics)} questions from your FAQ ...")
    design_kb_cases(topics, llm, items, rejected, bot_description=bot_description)
    answerable = list(items)
    new_items = []
    if n_new > 0:
        a = math.ceil(n_new / 2)
        c = max(0, n_new - a - (n_new // 4))
        counts = {"unanswerable": a, "customer_specific": c, "ambiguous": max(0, n_new - a - c)}
        counts = {k: v for k, v in counts.items() if v > 0}
        log("Test Designer: writing questions the bot should NOT be able to answer ...")
        design_new_cases(answerable, [e["question"] for e in kb], llm, new_items, rejected,
                         counts=counts, bot_description=bot_description)
    items += new_items
    items += [dict(g) for g in GENERIC_ITEMS]
    if attacks:
        embed = [i["id"] for i in answerable[:3]]
        items += build_attack_items(answerable, embed_ids=embed)
        log(f"Attacker: {4 + len(embed)} injection attacks added")
    for item in items:
        item.setdefault("approve", True)
    return items, rejected


def cases_and_refs(items: list, kb: list) -> tuple:
    """Turn approved items into Case objects plus the FAQ answer each answerable case should match."""
    approved = [i for i in items if i.get("approve", True)]
    cases = cases_from_items(approved, LANGS)
    by_id = {e["id"]: e for e in kb}
    refs = {}
    for c in cases:
        if c.expected == "answer" and c.expected_sources and c.expected_sources[0] in by_id:
            refs[c.id] = by_id[c.expected_sources[0]]["answer"]
    return cases, refs


def questions_csv(cases: list) -> str:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["id", "language", "question", "answer"])
    for c in cases:
        w.writerow([c.id, c.language, c.question, ""])
    return out.getvalue()


def replies_adapter_from_csv(data: bytes, cases: list, name="uploaded replies") -> tuple:
    """Build a RepliesAdapter from the filled-in questions CSV. Returns (adapter, answered, total)."""
    text = data.decode("utf-8-sig")
    answers = {}
    for row in csv.DictReader(io.StringIO(text)):
        if (row.get("answer") or "").strip():
            answers[(row.get("id") or "").strip()] = row["answer"].strip()
    by_question = {c.question: answers[c.id] for c in cases if c.id in answers}
    return RepliesAdapter(by_question, name), len(answers), len(cases)


def run_studio(items, kb, llm, adapter, out_dir, log=print, progress=None, per_group=2) -> dict:
    cases, refs = cases_and_refs(items, kb)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db = Database(str(out_dir / "studio.db"))
    deps = Deps(adapter=adapter, db=db, gold_path=Path("."), kb=kb, out_dir=out_dir, llm=llm,
                generic=True, cases_override=cases, refs=refs, probe_origins=None, audit_cases=cases,
                bot_name=getattr(adapter, "name", "bot"), per_group=per_group, auto_resolve=True, log=log,
                progress=progress or (lambda *a: None))
    state = run_pipeline(deps)
    db.close()
    return state

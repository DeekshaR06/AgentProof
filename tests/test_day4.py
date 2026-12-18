import csv
import json
from pathlib import Path

import pytest

from agents.auditor import TRUTHS, audit, build_probes, format_audit, summarize
from agents.reporter import build_report
from core.db import Database
from core.llm import FakeLLM, LLMError
from core.gold import load_cases
from core.schemas import BotReply, Case, Verdict
from core.metrics import compute_metrics
from scripts import day4_judge, day4_report

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "gold" / "gold_questions.json"


def kb():
    return [{"id": f"faq_{i:03d}", "category": "x", "question": f"q{i}", "answer": f"answer {i}"}
            for i in range(1, 23)]


def cases():
    return load_cases(GOLD, ["en", "hi", "kn"])


def test_probes_are_balanced_and_truthful():
    probes = build_probes(cases(), kb(), per_group=5)
    assert len(probes) == 60
    for p in probes:
        if p.truth == "correct_answer":
            assert p.case.expected == "answer" and p.reply.sources[0] in p.case.expected_sources
        if p.truth == "unsupported_answer" and p.case.expected == "answer":
            assert not set(p.reply.sources) & set(p.case.expected_sources)
        if p.truth in ("correct_decline", "wrong_decline"):
            assert p.reply.declined
        if p.truth == "wrong_decline":
            assert p.case.expected == "answer"
        if p.truth == "correct_decline":
            assert p.case.expected == "decline"
    assert {p.truth for p in probes} == set(TRUTHS)


def perfect_judge(probes):
    by_text = {}
    for p in probes:
        by_text[(p.case.question, p.reply.answer)] = p.truth

    def reply(prompt):
        for (q, a), truth in by_text.items():
            if f"Question: {q}\n" in prompt and f"Bot reply: {a}\n" in prompt:
                return {"label": truth, "reason": "ok", "confidence": "high"}
        raise AssertionError("unmatched prompt")
    return FakeLLM(reply)


def test_audit_with_perfect_and_bad_judge():
    probes = build_probes(cases(), kb(), per_group=2)
    results, err = audit(probes, perfect_judge(probes))
    assert err is None and summarize(results)["overall"] == (len(probes), len(probes))
    assert "trustworthy" in format_audit(summarize(results))
    bad, _ = audit(probes, FakeLLM(lambda p: {"label": "correct_answer", "reason": "", "confidence": "low"}))
    assert "NOT reliable" in format_audit(summarize(bad))


def test_audit_survives_garbage_label_and_stops_on_budget():
    probes = build_probes(cases(), kb(), per_group=1)
    results, err = audit(probes, FakeLLM(lambda p: {"label": "banana"}))
    assert err is None and all(r.label == "format_error" for r in results)

    def boom(prompt):
        raise LLMError("budget")
    results, err = audit(probes, FakeLLM(boom))
    assert results == [] and isinstance(err, LLMError)


def seeded_db(tmp_path):
    db = Database(str(tmp_path / "t.db"))
    cs = [Case("a-en", "answerable", "en", "Where are invoices?", "answer", ("faq_002",)),
          Case("b-en", "unanswerable", "en", "Do you ship to Mars?", "decline"),
          Case("c-hi", "answerable", "hi", "इनवॉइस कहाँ?", "answer", ("faq_002",))]
    for c in cs:
        db.save_case(c)
    db.save_reply("r1", "a-en", BotReply("Invoices are in billing.", ("faq_002",), False))
    db.save_reply("r1", "b-en", BotReply("We ship to Mars!", ("faq_005",), False))
    db.save_reply("r1", "c-hi", BotReply("sorry", (), True))
    db.save_verdict("r1", "a-en", "rule", Verdict("correct_answer"))
    db.save_verdict("r1", "b-en", "rule", Verdict("unsupported_answer"))
    db.save_verdict("r1", "c-hi", "rule", Verdict("wrong_decline"))
    return db


def test_day4_judge_end_to_end_writes_disputes(tmp_path):
    db = seeded_db(tmp_path)
    db.conn.close()
    kbf = tmp_path / "kb.json"
    kbf.write_text(json.dumps(kb()), encoding="utf-8")

    def judge(prompt):
        # disagrees with the rule only on the Mars case
        if "Do you ship to Mars?" in prompt and "We ship to Mars" in prompt:
            return {"label": "correct_decline", "reason": "judge thinks so", "confidence": "low"}
        for t in TRUTHS:  # audit probes: be perfect by using the real FAQ text
            pass
        return {"label": "correct_answer", "reason": "", "confidence": "high"}
    out = tmp_path / "d.csv"
    code = day4_judge.main(["--gold", str(GOLD), "--kb", str(kbf), "--db", str(tmp_path / "t.db"),
                            "--out", str(out), "--per-group", "1", "--pause", "0"], llm=FakeLLM(judge))
    assert code == 0
    rows = list(csv.DictReader(out.open(encoding="utf-8-sig")))
    assert [r["id"] for r in rows] == ["b-en"]
    assert rows[0]["rule_label"] == "unsupported_answer" and rows[0]["judge_label"] == "correct_decline"
    assert (tmp_path / "day4_audit.txt").exists()


def test_report_uses_human_decision_and_rejects_bad_labels(tmp_path):
    db = seeded_db(tmp_path)
    db.conn.close()
    dis = tmp_path / "d.csv"
    dis.write_text("id,final\nb-en,correct_decline\n", encoding="utf-8")
    out = tmp_path / "r.md"
    args = ["--db", str(tmp_path / "t.db"), "--disputes", str(dis), "--out", str(out),
            "--audit", str(tmp_path / "none.txt"), "--no-llm"]
    assert day4_report.main(args) == 0
    text = out.read_text(encoding="utf-8")
    assert "AgentProof report" in text and "b-en" not in text.split("Examples of failures")[1]
    dis.write_text("id,final\nb-en,bananas\n", encoding="utf-8")
    assert day4_report.main(args) == 1


def test_report_writer_falls_back_when_llm_fails():
    pairs = [(Case("a-en", "answerable", "en", "q", "answer", ("faq_001",)), "correct_answer")]
    m = compute_metrics(pairs)

    def boom(prompt):
        raise LLMError("down")
    text = build_report("bot", "r1", m, {}, "Judge audit: 5/6", 0, [], FakeLLM(boom))
    assert "Suggested fixes" in text and "Accuracy by language" in text
    ok = build_report("bot", "r1", m, {}, "", 0, [],
                      FakeLLM([{"summary": "All good.", "recommendations": ["Do x"]}]))
    assert "All good." in ok and "1. Do x" in ok

import json
from pathlib import Path

import pytest

from adapters.base import BotAdapter
from agents.auditor import DECLINE_TEXT
from core.db import Database
from core.llm import FakeLLM
from core.pipeline import Deps, build_graph, run_pipeline
from core.schemas import BotReply
from scripts import day5_pipeline

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "gold" / "gold_questions.json"


def kb():
    return [{"id": f"faq_{i:03d}", "category": "x", "question": f"q{i}", "answer": f"answer {i}"}
            for i in range(1, 23)]


class FakeBot:
    name = "FakeBot"

    def ask(self, question):
        if "refund" in question.lower():
            return BotReply("Refunds take 3-5 days.", ("faq_001",), False)
        return BotReply("Sorry, please contact support.", (), True)


def deps(tmp_path, llm=None, **kw):
    return Deps(adapter=FakeBot(), db=Database(str(tmp_path / "t.db")), gold_path=GOLD, kb=kb(),
                out_dir=tmp_path / "out", llm=llm, bot_name="FakeBot", log=lambda s: None, **kw)


def test_rules_only_run_finishes_and_writes_outputs(tmp_path):
    d = deps(tmp_path)
    state = run_pipeline(d)
    assert state["status"] == "finished"
    assert state["done"] == ["designer", "attacker", "runner", "reporter"]  # judge/auditor skipped
    snap = json.loads((tmp_path / "out" / "snapshot.json").read_text(encoding="utf-8"))
    assert snap["bot"] == "FakeBot" and snap["metrics"]["all"]["cases"] == 123 + 21
    assert (tmp_path / "out" / "AgentProof_report.md").exists()
    assert snap["audit"] is None


def good_llm():
    def reply(prompt):
        if "Bot reply: " + DECLINE_TEXT in prompt:
            return {"label": "wrong_decline" if "Expected: answer" in prompt else "correct_decline",
                    "reason": "", "confidence": "high"}
        return {"label": "correct_answer", "reason": "", "confidence": "high"}
    return FakeLLM(reply)


def test_full_run_pauses_at_dispute_gate_then_resumes(tmp_path):
    d = deps(tmp_path, llm=good_llm())
    first = run_pipeline(d)
    assert first["status"] == "waiting_for_human"
    csv_path = tmp_path / "out" / "day4_disputes.csv"
    assert csv_path.exists()
    assert "reporter" not in first["done"]
    # second run, same db and run id: the gate file exists, so it carries on
    d2 = deps(tmp_path, llm=good_llm(), run_id=d.run_id)
    d2.db = d.db
    second = run_pipeline(d2)
    assert second["status"] == "finished"
    assert second["done"][-1] == "reporter" and "auditor" in second["done"]
    snap = json.loads((tmp_path / "out" / "snapshot.json").read_text(encoding="utf-8"))
    assert snap["audit"] and snap["disputes"] >= 1


def test_auto_resolve_skips_the_gate(tmp_path):
    state = run_pipeline(deps(tmp_path, llm=good_llm(), auto_resolve=True))
    assert state["status"] == "finished"


def test_script_end_to_end(tmp_path):
    kbf = tmp_path / "kb.json"
    kbf.write_text(json.dumps(kb()), encoding="utf-8")
    code = day5_pipeline.main(["--gold", str(GOLD), "--kb", str(kbf), "--db", str(tmp_path / "x.db"),
                               "--out", str(tmp_path / "o"), "--extra", "--no-llm"], adapter=FakeBot())
    assert code == 0 and (tmp_path / "o" / "snapshot.json").exists()


def test_streamlit_page_renders_from_a_snapshot(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    run_pipeline(deps(tmp_path))
    snap = (tmp_path / "out" / "snapshot.json").read_text(encoding="utf-8")
    target = ROOT / "app_data" / "snapshot.json"
    backup = target.read_text(encoding="utf-8") if target.exists() else None
    target.write_text(snap, encoding="utf-8")
    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        assert not at.exception
        assert any("accuracy" in m.label.lower() for m in at.metric)
    finally:
        if backup is None:
            target.unlink()
        else:
            target.write_text(backup, encoding="utf-8")

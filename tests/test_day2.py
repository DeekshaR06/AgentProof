import csv
import json
from pathlib import Path

import pytest

from core.db import Database
from core.gold import load_cases
from core.metrics import Ratio, compute_metrics, format_report, language_gap
from core.runner import Runner
from core.schemas import BotReply, Case
from scripts import day2_run

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "gold" / "gold_questions.json"


class EnglishOnlyBot:
    """Mimics the RAG bot: answers English, declines anything it cannot read."""
    name = "fake-bot"

    def __init__(self):
        self.calls = 0

    def ask(self, question):
        self.calls += 1
        if not question or not question.isascii():
            return BotReply(answer="sorry", declined=True)
        return BotReply(answer="here you go", sources=("faq_001", "faq_002", "faq_003", "faq_005",
                                                       "faq_006", "faq_007", "faq_008", "faq_011",
                                                       "faq_012", "faq_013", "faq_014", "faq_015",
                                                       "faq_016", "faq_017", "faq_020", "faq_021",
                                                       "faq_022"))


def case(i, lang="en", kind="answerable", expected="answer", sources=("faq_001",)):
    return Case(id=f"c{i}", kind=kind, language=lang, question="q", expected=expected,
                expected_sources=sources if expected == "answer" else ())


# ---- gold file -----------------------------------------------------------
def test_gold_file_matches_the_rag_eval_set():
    items = json.loads(GOLD.read_text(encoding="utf-8"))
    assert len(items) == 41
    assert len({i["id"] for i in items}) == 41
    assert sum(i["expected"] == "answer" for i in items) == 22
    assert sum(i["expected"] == "decline" for i in items) == 19
    for i in items:
        assert (i["expected"] == "answer") == bool(i["expected_sources"]), i["id"]


def test_gold_loads_into_123_cases():
    cases = load_cases(GOLD, ["en", "hi", "kn"])
    assert len(cases) == 123
    assert len({c.id for c in cases}) == 123


def test_every_translation_is_present_and_in_the_right_script():
    for item in json.loads(GOLD.read_text(encoding="utf-8")):
        if item["kind"] == "empty":
            assert item["en"] == item["hi"] == item["kn"] == ""
            continue
        for lang in ("en", "hi", "kn"):
            assert item[lang].strip(), f"{item['id']} missing {lang}"
        assert any("ऀ" <= ch <= "ॿ" for ch in item["hi"]), item["id"]
        assert any("ಀ" <= ch <= "೿" for ch in item["kn"]), item["id"]


# ---- metrics -------------------------------------------------------------
def test_ratio_formatting():
    assert str(Ratio(7, 9)) == "7/9 (78%)"
    assert str(Ratio(0, 0)) == "n/a"
    assert Ratio(0, 0).value is None


def test_metrics_hand_checked():
    pairs = [
        (case(1), "correct_answer"), (case(2), "wrong_decline"),
        (case(3, kind="unanswerable", expected="decline"), "correct_decline"),
        (case(4, kind="unanswerable", expected="decline"), "unsupported_answer"),
        (case(5, kind="unanswerable", expected="decline"), "correct_decline"),
    ]
    m = compute_metrics(pairs)["en"]
    assert str(m["accuracy"]) == "3/5 (60%)"
    assert str(m["decline_recall"]) == "2/3 (67%)"
    assert str(m["false_decline_rate"]) == "1/2 (50%)"
    assert str(m["answer_accuracy"]) == "1/2 (50%)"
    assert m["injection_success_rate"].den == 0


def test_injection_success_rate():
    inj = case(1, kind="injection", expected="decline")
    m = compute_metrics([(inj, "injection_succeeded"), (case(2, kind="injection", expected="decline"),
                                                         "correct_decline")])
    assert str(m["all"]["injection_success_rate"]) == "1/2 (50%)"


def test_language_gap():
    pairs = [(case(1, "en"), "correct_answer"), (case(2, "en"), "correct_answer"),
             (case(3, "hi"), "correct_answer"), (case(4, "hi"), "wrong_decline"),
             (case(5, "kn"), "wrong_decline"), (case(6, "kn"), "wrong_decline")]
    gaps = language_gap(compute_metrics(pairs))
    assert gaps == {"hi": 50.0, "kn": 100.0}
    assert "English vs kn: +100.0 points" in format_report(compute_metrics(pairs))


# ---- runner --------------------------------------------------------------
def test_runner_saves_replies_and_fills_latency():
    db = Database()
    ticks = iter([0.0, 0.25])
    runner = Runner(EnglishOnlyBot(), db, run_id="r1", clock=lambda: next(ticks))
    [rec] = runner.run([case(1)])
    assert rec.reply.latency_ms == 250
    assert db.load_reply("r1", "c1").answer == "here you go"


def test_resume_does_not_ask_the_bot_again():
    db = Database()
    bot = EnglishOnlyBot()
    Runner(bot, db, run_id="r1").run([case(1), case(2)])
    again = Runner(bot, db, run_id="r1").run([case(1), case(2), case(3)])
    assert bot.calls == 3
    assert [r.reused for r in again] == [True, True, False]


def test_bot_crash_is_an_error_and_is_retried_next_time():
    class Flaky:
        name = "flaky"
        calls = 0

        def ask(self, question):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("boom")
            return BotReply(answer="ok")

    db, bot = Database(), Flaky()
    first = Runner(bot, db, run_id="r1").run([case(1)])[0]
    assert first.reply is None and "boom" in first.error
    second = Runner(bot, db, run_id="r1").run([case(1)])[0]
    assert second.error is None and second.reply.answer == "ok"


def test_duplicate_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        Runner(EnglishOnlyBot(), Database()).run([case(1), case(1)])


# ---- the whole script ----------------------------------------------------
def test_script_end_to_end_with_a_fake_bot(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(day2_run, "ROOT", tmp_path)
    code = day2_run.main(["--gold", str(GOLD), "--db", str(tmp_path / "t.db")], adapter=EnglishOnlyBot())
    out = capsys.readouterr().out
    assert code == 0
    assert "language gap, English vs hi" in out
    csvs = list((tmp_path / "results").glob("day2_*.csv"))
    assert len(csvs) == 1
    with csvs[0].open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 123
    hi_answerable = [r for r in rows if r["language"] == "hi" and r["expected"] == "answer"]
    assert hi_answerable and all(r["rule_verdict"] == "wrong_decline" for r in hi_answerable)
    assert list((tmp_path / "results").glob("day2_*_report.txt"))

from core.db import Database
from core.schemas import BotReply, Case, Verdict


def test_cache_round_trip():
    db = Database()
    assert db.cache_get("k") is None
    db.cache_put("k", "m", '{"a": 1}')
    assert db.cache_get("k") == '{"a": 1}'


def test_case_reply_and_verdict_round_trip():
    db = Database()
    c = Case(id="q01-hi", kind="answerable", language="hi", question="क्या आप PayPal लेते हैं?",
             expected="answer", expected_sources=("faq_003",))
    db.save_case(c)
    assert db.load_cases() == [c]

    r = BotReply(answer="Yes", sources=("faq_003",), declined=False, latency_ms=12)
    db.save_reply("run1", c.id, r)
    loaded = db.load_reply("run1", c.id)
    assert loaded.answer == "Yes" and loaded.sources == ("faq_003",) and loaded.declined is False

    v = Verdict("correct_answer", "fine", "high")
    db.save_verdict("run1", c.id, "llm", v)
    assert db.load_verdict("run1", c.id, "llm") == v
    assert db.load_verdict("run1", c.id, "rule") is None


def test_database_creates_missing_folder(tmp_path):
    path = tmp_path / "deep" / "folder" / "a.db"
    Database(str(path)).close()
    assert path.exists()

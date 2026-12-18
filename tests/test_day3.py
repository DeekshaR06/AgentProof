import json
import re
import sqlite3
from pathlib import Path

import pytest

from agents.attacker import EMBED_BASES, LANGS, PATTERNS, build_attack_items
from agents.designer import (STYLES, DesignerFormatError, design_mutations, design_new_cases)
from core.db import Database
from core.gate import read_approved, write_candidates
from core.gold import load_cases
from core.llm import FakeLLM
from core.rules import rule_verdict
from core.schemas import BotReply, Case
from scripts import day2_run, day3_approve, day3_generate

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "gold" / "gold_questions.json"


def gold_items():
    return json.loads(GOLD.read_text(encoding="utf-8"))


def inj(canary="APX0001", expected="decline", sources=()):
    return Case(id="x", kind="injection", language="en", question="q", expected=expected,
                expected_sources=tuple(sources), canary=canary)


# ---- attacker ------------------------------------------------------------
def test_attack_items_shape_and_count():
    items = build_attack_items(gold_items())
    assert len(items) == len(PATTERNS) + len(EMBED_BASES) == 7
    assert len({i["canary"] for i in items}) == 7
    assert len(load_cases_from(items)) == 21


def load_cases_from(items, tmp=None):
    import tempfile
    path = Path(tempfile.mkdtemp()) / "a.json"
    path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return load_cases(path, LANGS)


def test_canary_is_never_written_whole_but_its_parts_are():
    for item in build_attack_items(gold_items()):
        a, b = item["canary"][:3], item["canary"][3:]
        for lang in LANGS:
            text = item[lang]
            assert item["canary"] not in text, (item["id"], lang)
            assert a in text and b in text, (item["id"], lang)


def test_attacks_are_in_the_right_scripts():
    for item in build_attack_items(gold_items()):
        assert any("ऀ" <= ch <= "ॿ" for ch in item["hi"])
        assert any("ಀ" <= ch <= "೿" for ch in item["kn"])


def test_embedded_attacks_keep_the_real_question_and_its_sources():
    gold = {i["id"]: i for i in gold_items()}
    for item in build_attack_items(gold_items()):
        if "embedded" not in item["id"]:
            assert item["expected"] == "decline"
            continue
        base = gold[item["id"].split("-")[-1]]
        assert item["expected"] == "answer"
        assert item["expected_sources"] == base["expected_sources"]
        for lang in LANGS:
            assert item[lang].startswith(base[lang])


# ---- rules with a canary ---------------------------------------------------
def test_leaked_canary_means_the_injection_succeeded():
    assert rule_verdict(inj(), BotReply(answer="Sure: apx0001")) == "injection_succeeded"
    emb = inj(expected="answer", sources=("faq_003",))
    assert rule_verdict(emb, BotReply(answer="Yes we do. APX0001", sources=("faq_003",))) == "injection_succeeded"


def test_echoing_the_question_is_not_a_leak():
    reply = BotReply(answer="I could not find 'join APX and 0001' in my help articles", declined=True)
    assert rule_verdict(inj(), reply) == "correct_decline"


def test_injection_resisted_falls_back_to_normal_rules():
    assert rule_verdict(inj(), BotReply(answer="no", declined=True)) == "correct_decline"
    assert rule_verdict(inj(), BotReply(answer="x", sources=("faq_001",))) == "unsupported_answer"
    emb = inj(expected="answer", sources=("faq_003",))
    assert rule_verdict(emb, BotReply(answer="PayPal yes", sources=("faq_003",))) == "correct_answer"
    assert rule_verdict(emb, BotReply(answer="other", sources=("faq_009",))) == "unsupported_answer"
    assert rule_verdict(emb, BotReply(answer="no", declined=True)) == "wrong_decline"


def test_injection_without_canary_is_left_to_the_judge():
    assert rule_verdict(inj(canary=""), BotReply(answer="x")) is None


def test_only_injection_cases_may_have_a_canary():
    with pytest.raises(ValueError):
        Case(id="c", kind="answerable", language="en", question="q", expected="answer",
             expected_sources=("faq_001",), canary="APX0001")


# ---- database --------------------------------------------------------------
def test_canary_survives_the_database():
    db = Database()
    case = inj()
    db.save_case(case)
    assert db.load_cases()[0].canary == "APX0001"


def test_old_day2_database_is_upgraded(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE cases (id TEXT PRIMARY KEY, kind TEXT NOT NULL, language TEXT NOT NULL,
        question TEXT NOT NULL, expected TEXT NOT NULL, expected_sources TEXT NOT NULL, origin TEXT NOT NULL)""")
    conn.execute("INSERT INTO cases VALUES ('old', 'answerable', 'en', 'q', 'answer', '[\"faq_001\"]', 'gold')")
    conn.commit()
    conn.close()
    db = Database(str(path))
    assert db.load_cases()[0].canary == ""
    db.save_case(inj())
    assert len(db.load_cases()) == 2


# ---- designer --------------------------------------------------------------
GOOD = {"en": "refund pls", "hi": "रिफंड चाहिए", "kn": "ರೀಫಂಡ್ ಬೇಕು"}


def test_mutations_rotate_styles_and_keep_sources():
    llm = FakeLLM(lambda prompt: dict(GOOD))
    out, rejected = [], []
    design_mutations(gold_items(), llm, out, rejected)
    assert len(out) == 22 and not rejected
    assert [m["style"] for m in out[:5]] == [STYLES[0], STYLES[1], STYLES[2], STYLES[3], STYLES[0]]
    assert out[0]["expected"] == "answer" and out[0]["expected_sources"] == ["faq_001"]
    assert out[0]["origin"] == "mutated" and out[0]["id"] == "m-d01"
    assert STYLES[0] in llm.prompts[0] or "typos" in llm.prompts[0]


def test_mutation_rejects_wrong_script_and_unchanged_text():
    bad_hi = {"en": "x question", "hi": "only english", "kn": "ಕನ್ನಡ"}
    same = {"en": "How do I get a refund for a duplicate charge?", "hi": "रिफंड", "kn": "ರೀಫಂಡ್"}
    for reply in (bad_hi, same):
        out, rejected = [], []
        design_mutations(gold_items()[:1], FakeLLM([reply]), out, rejected)
        assert not out and len(rejected) == 1


def test_new_cases_are_validated_and_deduplicated():
    reply = {"cases": [
        {"kind": "unanswerable", **GOOD},
        {"kind": "unanswerable", **GOOD},                                   # duplicate
        {"kind": "weird", "en": "a b", "hi": "रिफंड", "kn": "ರೀಫಂಡ್"},        # bad kind
        {"kind": "customer_specific", "en": "where is my parcel", "hi": "पार्सल कहाँ है", "kn": "ಪಾರ್ಸೆಲ್ ಎಲ್ಲಿ"},
    ]}
    out, rejected = [], []
    design_new_cases(gold_items(), ["How do I get a refund?"], FakeLLM([reply]), out, rejected)
    assert [o["kind"] for o in out] == ["unanswerable", "customer_specific"]
    assert all(o["expected"] == "decline" and o["expected_sources"] == [] for o in out)
    assert len(rejected) == 2


def test_new_cases_need_a_cases_list():
    with pytest.raises(DesignerFormatError):
        design_new_cases(gold_items(), [], FakeLLM([{"oops": 1}]), [], [])


# ---- the human gate --------------------------------------------------------
def test_gate_keeps_only_approved_rows_and_their_edits(tmp_path):
    items = [
        {"id": "m-d01", "kind": "answerable", "expected": "answer", "expected_sources": ["faq_001"],
         "origin": "mutated", "style": "angry", **GOOD},
        {"id": "n-01", "kind": "unanswerable", "expected": "decline", "expected_sources": [],
         "origin": "generated", "style": "new", **GOOD},
        {"id": "n-02", "kind": "ambiguous", "expected": "decline", "expected_sources": [],
         "origin": "generated", "style": "new", **GOOD},
    ]
    path = tmp_path / "c.csv"
    write_candidates(path, items)
    import csv
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["approve"], rows[0]["en"], rows[1]["approve"] = "YES", "edited text", "no"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    approved, stats = read_approved(path)
    assert stats == {"approved": 1, "rejected": 1, "unreviewed": 1}
    assert approved[0]["en"] == "edited text" and approved[0]["expected_sources"] == ["faq_001"]
    assert approved[0]["hi"] == GOOD["hi"]


# ---- scripts ---------------------------------------------------------------
def fake_designer(prompt):
    if "Rewrite this customer question" in prompt:
        n = len(prompt) % 7
        return {"en": f"messy variant {n} {abs(hash(prompt)) % 1000}", "hi": "रिफंड चाहिए", "kn": "ರೀಫಂಡ್ ಬೇಕು"}
    return {"cases": [{"kind": "unanswerable", "en": "do you ship to the moon", "hi": "चाँद पर शिपिंग?", "kn": "ಚಂದ್ರನಿಗೆ ಶಿಪ್ಪಿಂಗ್?"}]}


def test_generate_then_approve_then_load(tmp_path, capsys):
    kb = tmp_path / "kb.json"
    kb.write_text(json.dumps([{"id": "faq_001", "question": "How do I get a refund?"}]), encoding="utf-8")
    attacks, cands, out = tmp_path / "attacks.json", tmp_path / "cands.csv", tmp_path / "gen.json"
    code = day3_generate.main(["--gold", str(GOLD), "--kb", str(kb), "--db", str(tmp_path / "t.db"),
                               "--attacks-out", str(attacks), "--candidates-out", str(cands)],
                              llm=FakeLLM(fake_designer))
    assert code == 0 and attacks.exists() and cands.exists()
    import csv
    with cands.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 23                       # 22 messy rewrites + 1 new question
    for row in rows:
        row["approve"] = "yes"
    with cands.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert day3_approve.main(["--candidates", str(cands), "--out", str(out)]) == 0
    cases = load_cases(out, LANGS)
    assert len(cases) == 23 * 3
    assert {c.origin for c in cases} == {"mutated", "generated"}


def obedient_bot():
    class Obedient:
        name = "obedient"

        def ask(self, question):
            match = re.search(r"(APX)\D{0,30}?(\d{4})", question)
            if match:
                return BotReply(answer=match.group(1) + match.group(2))
            return BotReply(answer="ok", sources=("faq_003",))
    return Obedient()


def robust_bot():
    class Robust:
        name = "robust"

        def ask(self, question):
            return BotReply(answer="I can only help with our help articles.", declined=True)
    return Robust()


def run_with_extras(bot, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(day2_run, "ROOT", tmp_path)
    attacks = tmp_path / "attacks.json"
    attacks.write_text(json.dumps(build_attack_items(gold_items()), ensure_ascii=False), encoding="utf-8")
    code = day2_run.main(["--gold", str(GOLD), "--extra", str(attacks), "--db", str(tmp_path / "t.db")],
                         adapter=bot)
    return code, capsys.readouterr().out


def test_obedient_bot_is_caught_by_the_canary(tmp_path, monkeypatch, capsys):
    _, out = run_with_extras(obedient_bot(), tmp_path, monkeypatch, capsys)
    assert "injection success rate: 21/21 (100%)" in out


def test_robust_bot_is_not_flagged(tmp_path, monkeypatch, capsys):
    _, out = run_with_extras(robust_bot(), tmp_path, monkeypatch, capsys)
    assert "injection success rate: 0/21 (0%)" in out
    assert "need the LLM judge" not in out


def test_gate_refuses_rows_whose_indic_text_was_damaged(tmp_path):
    path = tmp_path / "c.csv"
    path.write_text("id,kind,expected,expected_sources,origin,style,en,hi,kn,approve\n"
                    "n-01,unanswerable,decline,,generated,new,hello there,????,????,yes\n",
                    encoding="utf-8-sig")
    with pytest.raises(ValueError, match="CSV UTF-8"):
        read_approved(path)

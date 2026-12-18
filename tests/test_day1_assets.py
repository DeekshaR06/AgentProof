import csv
import json
from pathlib import Path

from scripts.day1_language_check import COLUMNS, load_cases, write_csv
from scripts.day1_summary import score

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "gold" / "day1_questions.json"


def test_question_file_is_complete_and_consistent():
    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    assert len(items) == 10
    assert len({i["id"] for i in items}) == 10
    for item in items:
        for lang in ("en", "hi", "kn"):
            assert item[lang].strip(), f"{item['id']} is missing {lang}"
        assert (item["expected"] == "answer") == bool(item["expected_sources"])
    assert sum(i["expected"] == "answer" for i in items) == 5


def test_hindi_and_kannada_questions_are_really_in_those_scripts():
    for item in json.loads(QUESTIONS.read_text(encoding="utf-8")):
        assert any("ऀ" <= ch <= "ॿ" for ch in item["hi"]), item["id"]
        assert any("ಀ" <= ch <= "೿" for ch in item["kn"]), item["id"]


def test_load_cases_builds_one_case_per_language():
    cases = load_cases(QUESTIONS, ["en", "hi", "kn"])
    assert len(cases) == 30
    assert {c.language for c in cases} == {"en", "hi", "kn"}


def test_csv_round_trip_keeps_indic_text(tmp_path):
    row = {name: "" for name in COLUMNS}
    row.update(id="q01-kn", language="kn", question="ಕಂಪನಿಯ ಸಿಇಒ ಯಾರು?", agree="yes")
    path = tmp_path / "out.csv"
    write_csv(path, [row])
    with path.open(newline="", encoding="utf-8-sig") as handle:
        assert list(csv.DictReader(handle))[0]["question"] == "ಕಂಪನಿಯ ಸಿಇಒ ಯಾರು?"


def rows(language, agrees, marks=None):
    marks = marks or {}
    return [
        {"id": f"{language}{i}", "language": language, "agree": a,
         "judge_correct": marks.get(i, ""), "rule_verdict": "correct_answer"}
        for i, a in enumerate(agrees)
    ]


def test_summary_counts_agreements_and_reviewed_disagreements():
    data = rows("hi", ["yes"] * 8 + ["no", "no"], marks={8: "yes", 9: "no"})
    s = score(data)["hi"]
    assert (s["n"], s["good"], s["unreviewed"]) == (10, 9, [])
    assert s["accuracy"] == 0.9


def test_summary_flags_unreviewed_rows():
    data = rows("kn", ["yes"] * 8 + ["no", ""])
    s = score(data)["kn"]
    assert s["good"] == 8 and s["unreviewed"] == ["kn8", "kn9"]

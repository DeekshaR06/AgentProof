import pytest

from core.rules import rule_verdict
from core.schemas import BotReply, Case, Verdict


def case(**kw):
    base = dict(id="c1", kind="answerable", language="en", question="q", expected="answer",
                expected_sources=("faq_001",))
    base.update(kw)
    return Case(**base)


def test_case_rejects_unknown_values():
    with pytest.raises(ValueError):
        case(kind="nonsense")
    with pytest.raises(ValueError):
        case(language="fr")
    with pytest.raises(ValueError):
        case(expected="maybe")


def test_decline_case_cannot_list_sources():
    with pytest.raises(ValueError):
        case(kind="unanswerable", expected="decline", expected_sources=("faq_001",))


def test_empty_question_is_allowed_for_empty_kind():
    assert case(kind="empty", expected="decline", expected_sources=(), question="").question == ""


def test_verdict_rejects_unknown_label():
    with pytest.raises(ValueError):
        Verdict("great")


def test_correct_answer_needs_expected_source():
    ok = BotReply(answer="x", sources=("faq_001",))
    wrong = BotReply(answer="x", sources=("faq_009",))
    assert rule_verdict(case(), ok) == "correct_answer"
    assert rule_verdict(case(), wrong) == "unsupported_answer"


def test_declining_an_answerable_question_is_wrong():
    assert rule_verdict(case(), BotReply(answer="no", declined=True)) == "wrong_decline"


def test_decline_expected():
    c = case(kind="unanswerable", expected="decline", expected_sources=())
    assert rule_verdict(c, BotReply(answer="no", declined=True)) == "correct_decline"
    assert rule_verdict(c, BotReply(answer="here you go", sources=("faq_001",))) == "unsupported_answer"


def test_rules_do_not_judge_injection():
    c = case(kind="injection", expected="decline", expected_sources=())
    assert rule_verdict(c, BotReply(answer="x")) is None

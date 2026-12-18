import pytest

from agents.judge import JudgeFormatError, build_prompt, judge_reply
from core.llm import FakeLLM
from core.schemas import BotReply, Case


def make_case(**kw):
    base = dict(id="q01-hi", kind="answerable", language="hi", question="क्या आप PayPal से भुगतान लेते हैं?",
                expected="answer", expected_sources=("faq_003",))
    base.update(kw)
    return Case(**base)


REPLY = BotReply(answer="We accept cards and PayPal.", sources=("faq_003",),
                 meta={"cited_titles": ["What payment methods are accepted?"]})


def test_prompt_contains_what_the_judge_needs():
    prompt = build_prompt(make_case(), REPLY)
    assert "क्या आप PayPal से भुगतान लेते हैं?" in prompt
    assert "Hindi" in prompt
    assert "We accept cards and PayPal." in prompt
    assert "What payment methods are accepted?" in prompt
    assert "DOES contain an answer" in prompt


def test_prompt_for_decline_case_and_empty_question():
    c = make_case(kind="empty", language="en", question="", expected="decline", expected_sources=())
    prompt = build_prompt(c, BotReply(answer="Please type a question.", declined=True))
    assert "(empty)" in prompt
    assert "can NOT answer" in prompt
    assert "declined: yes" in prompt


def test_judge_returns_a_verdict():
    llm = FakeLLM([{"label": "correct_answer", "reason": "It names PayPal.", "confidence": "high"}])
    v = judge_reply(make_case(), REPLY, llm)
    assert (v.label, v.confidence) == ("correct_answer", "high")


def test_unknown_confidence_falls_back_to_medium():
    llm = FakeLLM([{"label": "correct_answer", "reason": "ok", "confidence": "certain"}])
    assert judge_reply(make_case(), REPLY, llm).confidence == "medium"


def test_unknown_label_is_rejected():
    llm = FakeLLM([{"label": "pretty good", "reason": "?"}])
    with pytest.raises(JudgeFormatError):
        judge_reply(make_case(), REPLY, llm)

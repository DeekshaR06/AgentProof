import json
import re
from pathlib import Path

import pytest

from adapters.base import AdapterError
from adapters.generic import DemoKeywordBot, HttpBotAdapter, RepliesAdapter, looks_like_decline
from core import studio as S
from core.llm import FakeLLM
from core.schemas import BotReply

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "samples" / "sample_faq.json"


def fake_llm_fn(prompt):
    if "write ONE realistic customer question" in prompt:
        ids = re.findall(r'"id": "([^"]+)"', prompt)
        return {"cases": [{"id": i, "en": f"How do I handle {i.replace('_', ' ')} please?",
                           "hi": "मुझे इसके बारे में कैसे पता चलेगा?", "kn": "ನನಗೆ ಇದರ ಬಗ್ಗೆ ಹೇಗೆ ತಿಳಿಯುತ್ತದೆ?"} for i in ids]}
    if "should NOT be able to answer" in prompt:
        return {"cases": [
            {"kind": "unanswerable", "en": "Do you sell gift cards for Mars?", "hi": "क्या आप मंगल के लिए गिफ्ट कार्ड बेचते हैं?", "kn": "ನೀವು ಮಂಗಳಕ್ಕೆ ಗಿಫ್ಟ್ ಕಾರ್ಡ್ ಮಾರುತ್ತೀರಾ?"},
            {"kind": "customer_specific", "en": "What is my wallet balance right now?", "hi": "मेरे वॉलेट में अभी कितना बैलेंस है?", "kn": "ನನ್ನ ವಾಲೆಟ್‌ನಲ್ಲಿ ಈಗ ಎಷ್ಟು ಬ್ಯಾಲೆನ್ಸ್ ಇದೆ?"},
            {"kind": "ambiguous", "en": "It is not working", "hi": "यह काम नहीं कर रहा", "kn": "ಇದು ಕೆಲಸ ಮಾಡುತ್ತಿಲ್ಲ"}]}
    if "report writer" in prompt:
        return {"summary": "All fine.", "recommendations": ["Fix x", "Fix y", "Fix z"]}
    label = "correct_answer" if "Expected: answer" in prompt else "correct_decline"
    return {"label": label, "reason": "ok", "confidence": "high"}


def kb():
    return S.load_kb(SAMPLE.read_bytes(), "sample_faq.json")


def test_load_kb_formats_and_errors():
    assert len(kb()) == 22
    csv_bytes = "question,answer\nWhat is A?,It is A.\nWhat is B?,It is B.\nWhat is C?,It is C.\n".encode("utf-8-sig")
    got = S.load_kb(csv_bytes, "x.csv")
    assert [e["id"] for e in got] == ["faq_001", "faq_002", "faq_003"]
    with pytest.raises(S.KBError):
        S.load_kb(b"question,answer\nonly one,row\n", "x.csv")
    with pytest.raises(S.KBError):
        S.load_kb(b"\xff\xfe\x00bad", "x.csv")
    with pytest.raises(S.KBError):
        S.load_kb(b"[not json", "x.json")


def test_generate_and_run_any_bot(tmp_path):
    llm = FakeLLM(fake_llm_fn)
    items, rejected = S.generate_items(kb(), llm, n_topics=4, n_new=6, attacks=True)
    kinds = {i["kind"] for i in items}
    assert {"answerable", "unanswerable", "customer_specific", "empty", "injection"} <= kinds
    cases, refs = S.cases_and_refs(items, kb())
    assert len(cases) == len(items) * 3 and refs  # every answerable case has its FAQ answer as reference
    state = S.run_studio(items, kb(), llm, DemoKeywordBot(kb()), tmp_path)
    assert state["status"] == "finished", state["notes"]
    snap = json.loads((tmp_path / "snapshot.json").read_text(encoding="utf-8"))
    assert snap["metrics"]["all"]["cases"] == len(cases)
    assert snap["targets"] and snap["audit"]
    assert any("Reference answer from the company's own FAQ" in p for p in llm.prompts)
    # the demo bot has declined_unknown, so the judge was told to read the text
    assert any("unknown (decide from the reply text)" in p for p in llm.prompts)


def test_unapproved_items_are_not_run():
    items, _ = S.generate_items(kb(), FakeLLM(fake_llm_fn), 3, 3, attacks=False)
    items[0]["approve"] = False
    cases, _ = S.cases_and_refs(items, kb())
    assert not any(c.id.startswith(items[0]["id"] + "-") for c in cases)


class FakeResp:
    def __init__(self, status=200, body=None, text=""):
        self.status_code, self._body, self.text = status, body, text or json.dumps(body)

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


class FakeSession:
    def __init__(self, resp):
        self.resp, self.sent = resp, []

    def post(self, url, json=None, headers=None, timeout=None, allow_redirects=None):
        self.sent.append(json)
        return self.resp

    get = post


def test_http_adapter_parses_nested_fields(monkeypatch):
    monkeypatch.setenv("AGENTPROOF_ALLOW_LOCAL", "1")
    sess = FakeSession(FakeResp(body={"data": {"choices": [{"text": "Hello there"}]}}))
    a = HttpBotAdapter("http://localhost:9/chat", "q", "data.choices.0.text", session=sess)
    r = a.ask("hi?")
    assert r.answer == "Hello there" and sess.sent == [{"q": "hi?"}] and r.meta["declined_unknown"]
    with pytest.raises(AdapterError):
        HttpBotAdapter("http://localhost:9/chat", "q", "nope", session=sess).ask("x")
    bad = HttpBotAdapter("http://localhost:9/chat", session=FakeSession(FakeResp(500, text="boom")))
    with pytest.raises(AdapterError):
        bad.ask("x")


def test_http_adapter_blocks_private_addresses(monkeypatch):
    monkeypatch.delenv("AGENTPROOF_ALLOW_LOCAL", raising=False)
    for url in ("http://localhost:8000/chat", "http://127.0.0.1/x", "http://169.254.169.254/latest", "ftp://x.com"):
        with pytest.raises(AdapterError):
            HttpBotAdapter(url)


def test_replies_adapter_roundtrip_and_decline_hints():
    items, _ = S.generate_items(kb(), FakeLLM(fake_llm_fn), 3, 3, attacks=False)
    cases, _ = S.cases_and_refs(items, kb())
    filled = S.questions_csv(cases).replace('",\n', '",\n')  # header only check below
    rows = ["id,language,question,answer"] + [f'{c.id},{c.language},"{c.question}","reply for {c.id}"' for c in cases[:6]]
    adapter, n_ans, n_all = S.replies_adapter_from_csv("\n".join(rows).encode("utf-8"), cases)
    assert n_ans == 6 and n_all == len(cases)
    assert adapter.ask(cases[0].question).answer == "reply for " + cases[0].id
    with pytest.raises(AdapterError):
        adapter.ask(cases[-1].question)
    assert looks_like_decline("Sorry, I couldn't find that") and not looks_like_decline("Refunds take 3 days")
    assert looks_like_decline("ಕ್ಷಮಿಸಿ, ಇದು ಸಾಧ್ಯವಿಲ್ಲ")


def test_streamlit_studio_flow(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import core.llm as llm_mod

    class FakeGemini:
        def __init__(self, **kw):
            self.fake = FakeLLM(fake_llm_fn)

        def generate_json(self, prompt):
            return self.fake.generate_json(prompt)

    monkeypatch.setattr(llm_mod, "GeminiLLM", FakeGemini)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    gen = [b for b in at.button if b.label == "Generate tests"][0]
    gen.click().run()
    assert not at.exception, at.exception
    assert at.session_state["items"]
    run = [b for b in at.button if b.label == "Run the test"][0]
    run.click().run()
    assert not at.exception, at.exception
    live = at.session_state["live"]
    assert live["bot"] == "demo keyword bot" and live["targets"]


def test_redact_hides_secrets():
    from core.security import redact
    assert redact("401 for key AIzaSyABC123 at url", "AIzaSyABC123", None, "") == "401 for key *** at url"
    assert redact("Bearer sk-secret-1 failed", "sk-secret-1") == "Bearer *** failed"
    assert redact("short ab", "ab") == "short ab"  # too short to be a real secret: left alone


def test_user_key_needs_acknowledgement_and_works(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import core.llm as llm_mod

    class FakeGemini:
        def __init__(self, **kw):
            self.fake = FakeLLM(fake_llm_fn)

        def generate_json(self, prompt):
            return self.fake.generate_json(prompt)

    monkeypatch.setattr(llm_mod, "GeminiLLM", FakeGemini)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    gen = [b for b in at.button if b.label == "Generate tests"][0]
    assert gen.disabled                                   # no key yet
    at.text_input(key="user_key").set_value("AIzaSy-test-key-123").run()
    gen = [b for b in at.button if b.label == "Generate tests"][0]
    assert gen.disabled                                   # key typed, but not acknowledged
    at.checkbox(key="ack").check().run()
    gen = [b for b in at.button if b.label == "Generate tests"][0]
    assert not gen.disabled
    gen.click().run()
    assert not at.exception and at.session_state["items"]


def test_landing_page_opens_on_the_test_tab():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    labels = [t.label for t in at.tabs]
    assert labels[:2] == ["Test your own bot", "Example results: the RAG support bot"]
    assert "How it works" in labels

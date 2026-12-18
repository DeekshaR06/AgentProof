import pytest

from core.db import Database
from core.llm import (BudgetExceeded, FakeLLM, GeminiLLM, LLMError, LLMFormatError,
                      extract_json)


class Response:
    def __init__(self, text):
        self.text = text


class StubClient:
    """Pretends to be google.genai.Client."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return Response(outcome)


class ApiError(Exception):
    def __init__(self, code):
        super().__init__(f"api error {code}")
        self.code = code


def make(client, **kw):
    return GeminiLLM(client=client, model="test-model", sleep=lambda s: None, **kw)


def test_extract_json_handles_fences_and_noise():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": 2} Hope that helps') == {"a": 2}


@pytest.mark.parametrize("bad", [None, "", "   ", "no json here", "{broken", "[1, 2]"])
def test_extract_json_rejects_bad_replies(bad):
    with pytest.raises(LLMFormatError):
        extract_json(bad)


def test_cache_means_second_call_is_free():
    client = StubClient(['{"label": "x"}'])
    llm = make(client, db=Database())
    assert llm.generate_json("p") == {"label": "x"}
    assert llm.generate_json("p") == {"label": "x"}
    assert client.calls == 1 and llm.cache_hits == 1


def test_bad_json_is_not_cached():
    db = Database()
    llm = make(StubClient(["oops", '{"ok": true}']), db=db)
    with pytest.raises(LLMFormatError):
        llm.generate_json("p")
    assert llm.generate_json("p") == {"ok": True}


def test_retries_on_rate_limit_then_succeeds():
    client = StubClient([ApiError(429), ApiError(503), '{"ok": 1}'])
    assert make(client).generate_json("p") == {"ok": 1}
    assert client.calls == 3


def test_does_not_retry_on_bad_key():
    client = StubClient([ApiError(400)])
    with pytest.raises(ApiError):
        make(client).generate_json("p")
    assert client.calls == 1


def test_budget_stops_the_run():
    client = StubClient(['{"a": 1}', '{"a": 2}'])
    llm = make(client, max_calls=1)
    llm.generate_json("p1")
    with pytest.raises(BudgetExceeded):
        llm.generate_json("p2")
    assert client.calls == 1


def test_pacing_waits_between_calls():
    waits = []
    now = [0.0]
    llm = GeminiLLM(client=StubClient(['{"a": 1}', '{"a": 2}']), model="m", min_interval_s=2.0,
                    sleep=waits.append, clock=lambda: now[0])
    llm.generate_json("p1")
    now[0] = 0.5
    llm.generate_json("p2")
    assert waits == [1.5]


def test_missing_key_gives_a_helpful_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiLLM()


def test_fake_llm_records_prompts():
    fake = FakeLLM([{"a": 1}])
    assert fake.generate_json("hello") == {"a": 1}
    assert fake.prompts == ["hello"]
    with pytest.raises(LLMError):
        fake.generate_json("again")


def test_waits_as_long_as_the_api_asks_on_429():
    waits = []
    client = StubClient([ApiError(429), '{"ok": 1}'])
    client.outcomes[0] = type("RateLimited", (ApiError,), {})(429)
    client.outcomes[0].args = ("429 RESOURCE_EXHAUSTED. Please retry in 58.0s.",)
    llm = GeminiLLM(client=client, model="m", sleep=waits.append)
    assert llm.generate_json("p") == {"ok": 1}
    assert waits == [59.0]

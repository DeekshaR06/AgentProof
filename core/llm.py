"""The one place AgentProof talks to an LLM.

Every other module asks for ``generate_json(prompt)`` and gets a dict back, so the
LLM can be swapped (Gemini today, anything later) and replaced by ``FakeLLM`` in tests.

Three protections for the free tier:
  * a SQLite cache, so an identical prompt is never sent twice,
  * a call budget, so a bug cannot burn the daily quota,
  * retries with a pause when the API says "slow down" (429) or is briefly down.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Callable, Optional

DEFAULT_MODEL = "gemini-3.8-flash"  # override with the GEMINI_MODEL environment variable


class LLMError(Exception):
    """Anything that went wrong while calling the LLM."""


class LLMFormatError(LLMError):
    """The LLM answered, but not with the JSON we asked for."""


class BudgetExceeded(LLMError):
    """The call budget for this run is used up."""


def extract_json(text: Optional[str]) -> dict:
    """Parse a JSON object out of an LLM reply, tolerating markdown fences."""
    if not text or not text.strip():
        raise LLMFormatError("the LLM returned an empty reply")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise LLMFormatError(f"no JSON object found in reply: {text[:120]!r}")
    try:
        data = json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError as exc:
        raise LLMFormatError(f"reply is not valid JSON ({exc}): {text[:120]!r}") from exc
    if not isinstance(data, dict):
        raise LLMFormatError("expected a JSON object")
    return data


def _retryable(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return code in (429, 500, 502, 503, 504)


def _retry_after(exc: Exception) -> float:
    """Seconds the API asked us to wait ("Please retry in 58.0s"), or 0 if it did not say."""
    match = re.search(r"retry in ([0-9.]+)s", str(exc)) or re.search(r"retryDelay'?\"?: ?'?\"?(\d+)s", str(exc))
    return float(match.group(1)) if match else 0.0


class GeminiLLM:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        db=None,
        max_calls: Optional[int] = None,
        min_interval_s: float = 0.0,
        client=None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
        self.db = db
        self.max_calls = max_calls
        self.min_interval_s = min_interval_s
        self.calls = 0
        self.cache_hits = 0
        self._sleep = sleep
        self._clock = clock
        self._last_call: Optional[float] = None
        if client is None:
            key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise LLMError(
                    "No API key found. Set the GEMINI_API_KEY environment variable "
                    "(see README step 2). Never put the key in a file you commit."
                )
            from google import genai  # imported late so tests do not need the package

            client = genai.Client(api_key=key)
        self._client = client

    def generate_json(self, prompt: str) -> dict:
        key = hashlib.sha256(f"{self.model}\n{prompt}".encode("utf-8")).hexdigest()
        if self.db is not None:
            cached = self.db.cache_get(key)
            if cached is not None:
                self.cache_hits += 1
                return extract_json(cached)
        text = self._call(prompt)
        data = extract_json(text)  # raises LLMFormatError before anything is cached
        if self.db is not None:
            self.db.cache_put(key, self.model, text)
        return data

    def _pace(self) -> None:
        if self.min_interval_s and self._last_call is not None:
            wait = self.min_interval_s - (self._clock() - self._last_call)
            if wait > 0:
                self._sleep(wait)
        self._last_call = self._clock()

    def _call(self, prompt: str) -> str:
        delays = (2, 4, 8)
        for attempt in range(len(delays) + 1):
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise BudgetExceeded(f"call budget of {self.max_calls} reached")
            try:
                self._pace()
                self.calls += 1
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config={"temperature": 0, "response_mime_type": "application/json"},
                )
                return response.text
            except Exception as exc:  # noqa: BLE001 - the SDK raises its own error types
                if attempt < len(delays) and _retryable(exc):
                    # when the API says how long to wait, believe it (capped, so a bug cannot hang us)
                    self._sleep(max(delays[attempt], min(_retry_after(exc) + 1, 90)))
                    continue
                raise
        raise LLMError("unreachable")  # pragma: no cover


class FakeLLM:
    """A stand-in for tests: returns scripted replies and records the prompts it saw."""

    def __init__(self, replies) -> None:
        self._replies = list(replies) if not callable(replies) else replies
        self.prompts: list = []

    def generate_json(self, prompt: str) -> dict:
        self.prompts.append(prompt)
        if callable(self._replies):
            return self._replies(prompt)
        if not self._replies:
            raise LLMError("FakeLLM has no more scripted replies")
        return self._replies.pop(0)

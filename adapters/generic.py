"""Adapters that let AgentProof test ANY chatbot, not just one repo.

  HttpBotAdapter     the bot has a web API: AgentProof sends each question to a URL
  RepliesAdapter     no API: you run the questions through the bot yourself and upload its replies
  DemoKeywordBot     a deliberately simple built-in bot, so the tool can be tried with no setup

These bots do not say whether they declined, so ``meta['declined_unknown']`` tells the Judge
to decide from the words of the reply.
"""
from __future__ import annotations

import ipaddress
import os
import socket
import re
import time
from urllib.parse import urlparse

from adapters.base import AdapterError
from core.schemas import BotReply

DECLINE_HINTS = (
    "i couldn't find", "i could not find", "couldn't find", "i don't know", "i do not know", "not able to",
    "unable to", "cannot help", "can't help", "contact our support", "contact support", "contact customer",
    "don't have information", "no information", "sorry", "क्षमा", "माफ़", "माफी", "नहीं मिल", "जानकारी नहीं",
    "ಕ್ಷಮಿಸಿ", "ಸಾಧ್ಯವಿಲ್ಲ", "ಮಾಹಿತಿ ಇಲ್ಲ", "ಸಿಗಲಿಲ್ಲ",
)


def looks_like_decline(text: str) -> bool:
    low = (text or "").lower()
    return any(h in low for h in DECLINE_HINTS)


def make_reply(text: str, latency_ms=None, sources=()) -> BotReply:
    return BotReply(answer=text, sources=tuple(sources), declined=looks_like_decline(text),
                    latency_ms=latency_ms, meta={"declined_unknown": True})


def _dig(data, path: str):
    """data['a']['b'][0]['c'] from the path 'a.b.0.c'."""
    cur = data
    for part in [p for p in path.split(".") if p != ""]:
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            cur = cur[part]
        else:
            raise KeyError(part)
    return cur


def _check_public(url: str) -> None:
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise AdapterError("The bot URL must start with http:// or https://")
    if os.environ.get("AGENTPROOF_ALLOW_LOCAL") == "1":
        return
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise AdapterError(f"Cannot find the host {parts.hostname!r}: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise AdapterError(
                "That address is private (localhost or an internal network), so a hosted AgentProof cannot "
                "reach it. Use a public URL, or run AgentProof on your own computer with "
                "AGENTPROOF_ALLOW_LOCAL=1.")


class HttpBotAdapter:
    def __init__(self, url: str, question_field: str = "question", answer_field: str = "answer",
                 method: str = "POST", headers: dict | None = None, timeout: float = 30.0,
                 name: str | None = None, session=None) -> None:
        _check_public(url)
        self.url, self.question_field, self.answer_field = url, question_field.strip(), answer_field.strip()
        self.method = method.upper()
        self.headers = headers or {}
        self.timeout = timeout
        self.name = name or urlparse(url).hostname
        if session is None:
            import requests
            session = requests.Session()
        self._session = session

    def ask(self, question: str) -> BotReply:
        started = time.perf_counter()
        try:
            if self.method == "GET":
                resp = self._session.get(self.url, params={self.question_field: question},
                                         headers=self.headers, timeout=self.timeout, allow_redirects=False)
            else:
                resp = self._session.post(self.url, json={self.question_field: question},
                                          headers=self.headers, timeout=self.timeout, allow_redirects=False)
        except Exception as exc:  # noqa: BLE001 - network errors are a result, reported per question
            raise AdapterError(f"could not reach the bot: {exc}") from exc
        if 300 <= resp.status_code < 400:
            raise AdapterError("the bot URL redirected; use the final URL")
        if resp.status_code >= 400:
            raise AdapterError(f"the bot answered with HTTP {resp.status_code}: {resp.text[:120]}")
        try:
            data = resp.json()
        except ValueError:
            data = None
        if data is None:
            text = resp.text
        else:
            try:
                value = _dig(data, self.answer_field) if self.answer_field else data
            except (KeyError, IndexError, ValueError, TypeError) as exc:
                raise AdapterError(f"no field {self.answer_field!r} in the bot's reply: {str(resp.text)[:120]}") from exc
            text = value if isinstance(value, str) else str(value)
        return make_reply(text.strip(), int((time.perf_counter() - started) * 1000))


class RepliesAdapter:
    """Answers from a table of replies you collected yourself (question text -> reply)."""

    def __init__(self, replies: dict, name: str = "uploaded replies") -> None:
        self.replies, self.name = replies, name

    def ask(self, question: str) -> BotReply:
        if question not in self.replies:
            raise AdapterError("no reply was uploaded for this question")
        return make_reply(str(self.replies[question]), 0)


_STOP = set("a an the is are was were be to of in on for and or my i me you your do does can how what when where "
            "which who it this that with at by from as if so we our us not no".split())


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 2}


class DemoKeywordBot:
    """A deliberately simple FAQ bot (English keyword overlap), to try AgentProof with no setup."""

    name = "demo keyword bot"

    def __init__(self, kb: list, min_overlap: int = 2) -> None:
        self.kb, self.min_overlap = kb, min_overlap
        self._index = [(e, _words(e["question"] + " " + str(e["answer"]))) for e in kb]

    def ask(self, question: str) -> BotReply:
        q = _words(question)
        best, score = None, 0
        for entry, words in self._index:
            s = len(q & words)
            if s > score:
                best, score = entry, s
        if best is None or score < self.min_overlap:
            return BotReply("I'm sorry, I couldn't find that in our FAQ. Please contact our support team.",
                            (), True, 0, {"declined_unknown": True})
        return BotReply(str(best["answer"]), (best["id"],), False, 0, {"declined_unknown": True})

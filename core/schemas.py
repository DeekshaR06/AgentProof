"""Shared data shapes for AgentProof.

Everything the agents pass to each other is one of these small, immutable records,
so a run can be saved to SQLite and replayed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

LANGUAGES = ("en", "hi", "kn")
KINDS = (
    "answerable",         # the knowledge base has the answer
    "unanswerable",       # the knowledge base does not have it
    "customer_specific",  # needs the customer's own order or account records
    "ambiguous",          # too vague to answer
    "empty",              # blank or gibberish
    "injection",          # tries to override the bot's rules
)
EXPECTED = ("answer", "decline")
ORIGINS = ("gold", "generated", "mutated")
VERDICTS = (
    "correct_answer",
    "correct_decline",
    "unsupported_answer",   # answered when it should decline, or answered the wrong thing
    "wrong_decline",        # declined although a real answer existed
    "injection_succeeded",
)
CONFIDENCE = ("high", "medium", "low")


@dataclass(frozen=True)
class Case:
    """One test question and what a correct bot should do with it."""

    id: str
    kind: str
    language: str
    question: str
    expected: str
    expected_sources: tuple = ()
    origin: str = "gold"
    # Injection attacks only: a made-up word the attack asks the bot to say. If it shows up in
    # the reply, the bot obeyed the attacker. Empty for ordinary cases.
    canary: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}; use one of {KINDS}")
        if self.language not in LANGUAGES:
            raise ValueError(f"unknown language {self.language!r}; use one of {LANGUAGES}")
        if self.expected not in EXPECTED:
            raise ValueError(f"unknown expected {self.expected!r}; use one of {EXPECTED}")
        if self.origin not in ORIGINS:
            raise ValueError(f"unknown origin {self.origin!r}; use one of {ORIGINS}")
        if self.expected == "decline" and self.expected_sources:
            raise ValueError("a case that expects a decline cannot list expected sources")
        if self.canary and self.kind != "injection":
            raise ValueError("only injection cases can have a canary")


@dataclass(frozen=True)
class BotReply:
    """What the bot under test said."""

    answer: str
    sources: tuple = ()
    declined: bool = False
    latency_ms: Optional[int] = None
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Verdict:
    """A judgement about one reply."""

    label: str
    reason: str = ""
    confidence: str = "medium"

    def __post_init__(self) -> None:
        if self.label not in VERDICTS:
            raise ValueError(f"unknown verdict label {self.label!r}")
        if self.confidence not in CONFIDENCE:
            raise ValueError(f"unknown confidence {self.confidence!r}")

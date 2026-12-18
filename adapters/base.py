"""The contract every bot under test must meet.

A bot adapter is any object with a ``name`` and an ``ask(question) -> BotReply`` method.
That is all AgentProof needs, so any bot becomes testable by writing one small adapter.
"""
from __future__ import annotations

from typing import Protocol

from core.schemas import BotReply


class AdapterError(Exception):
    """The bot under test could not be set up or called."""


class BotAdapter(Protocol):
    name: str

    def ask(self, question: str) -> BotReply:
        ...

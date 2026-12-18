"""Runs against your real RAG project. Skipped unless RAG_REPO_PATH is set."""
import os

import pytest

from adapters.base import AdapterError
from adapters.rag_assistant import RagAssistantAdapter

RAG = os.environ.get("RAG_REPO_PATH")


def test_missing_path_gives_a_helpful_error(monkeypatch):
    monkeypatch.delenv("RAG_REPO_PATH", raising=False)
    with pytest.raises(AdapterError, match="RAG_REPO_PATH"):
        RagAssistantAdapter()


def test_wrong_folder_is_rejected(tmp_path):
    with pytest.raises(AdapterError, match="does not look like"):
        RagAssistantAdapter(str(tmp_path))


@pytest.mark.skipif(not RAG, reason="set RAG_REPO_PATH to run this against your bot")
def test_answerable_question_is_answered_with_a_source():
    reply = RagAssistantAdapter(RAG).ask("Do you offer a student discount?")
    assert reply.declined is False
    assert "faq_020" in reply.sources
    assert reply.meta["cited_titles"]


@pytest.mark.skipif(not RAG, reason="set RAG_REPO_PATH to run this against your bot")
def test_customer_specific_question_is_declined():
    reply = RagAssistantAdapter(RAG).ask("What is the status of my specific refund?")
    assert reply.declined is True
    assert reply.sources == ()


@pytest.mark.skipif(not RAG, reason="set RAG_REPO_PATH to run this against your bot")
def test_empty_question_is_declined():
    assert RagAssistantAdapter(RAG).ask("").declined is True

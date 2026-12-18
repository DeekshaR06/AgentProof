"""Adapter for your AI Customer Support Assistant (the evidence-aware RAG project).

It imports your project's own ``SupportAssistant`` and calls it in-process, so no server
is needed. Point ``RAG_REPO_PATH`` at your local clone of that project, and run its
``python train.py`` once so the ``models/`` folder exists.
"""
from __future__ import annotations

import contextlib
import importlib
import os
import sys
import time
from pathlib import Path
from typing import Optional

from adapters.base import AdapterError
from core.schemas import BotReply


@contextlib.contextmanager
def _working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class RagAssistantAdapter:
    name = "ai-support-assistant-rag"

    def __init__(self, repo_path: Optional[str] = None) -> None:
        raw = repo_path or os.environ.get("RAG_REPO_PATH")
        if not raw:
            raise AdapterError(
                "Set RAG_REPO_PATH to the folder of your AI-Support-Assistant-Rag clone "
                "(README step 3)."
            )
        self.repo = Path(raw).expanduser().resolve()
        if not (self.repo / "src" / "pipeline.py").exists():
            raise AdapterError(f"{self.repo} does not look like the RAG project (no src/pipeline.py).")
        if not (self.repo / "models").exists():
            raise AdapterError(
                f"{self.repo / 'models'} is missing. Run `python train.py` inside the RAG project first."
            )
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))
        with _working_directory(self.repo):
            pipeline = importlib.import_module("src.pipeline")
            self._assistant = pipeline.SupportAssistant()

    def ask(self, question: str) -> BotReply:
        started = time.perf_counter()
        with _working_directory(self.repo):
            result = self._assistant.handle(question)
        latency_ms = int((time.perf_counter() - started) * 1000)
        sources = tuple(str(s) for s in result.get("sources", []))
        titles = {item["id"]: item["question"] for item in result.get("retrieved", [])}
        return BotReply(
            answer=str(result.get("answer", "")),
            sources=sources,
            declined=bool(result.get("abstained", False)),
            latency_ms=latency_ms,
            meta={
                "abstain_reason": result.get("abstain_reason"),
                "cited_titles": [titles[s] for s in sources if s in titles],
            },
        )

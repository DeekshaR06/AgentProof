"""The Runner: ask the bot under test every question and save every reply.

No LLM is involved, so it costs nothing. Two properties matter:

* Resumable. Each reply is saved the moment it arrives, keyed by (run id, case id).
  If the run stops, run it again with the same run id and finished cases are reused.
* Honest about failures. If the bot crashes on a question, that is recorded as an error
  (not saved), so it is retried next time and never silently counted as a decline.
"""
from __future__ import annotations

import dataclasses
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Optional

from core.db import Database
from core.schemas import BotReply, Case


@dataclass(frozen=True)
class RunRecord:
    case: Case
    reply: Optional[BotReply]
    error: Optional[str] = None
    reused: bool = False


class Runner:
    def __init__(self, adapter, db: Database, run_id: Optional[str] = None,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        self.adapter = adapter
        self.db = db
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self._clock = clock

    def run(self, cases, on_record: Optional[Callable[[RunRecord], None]] = None) -> list:
        cases = list(cases)
        ids = [c.id for c in cases]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate case ids: every case needs its own id")

        records = []
        for case in cases:
            self.db.save_case(case)
            record = self._run_one(case)
            records.append(record)
            if on_record is not None:
                on_record(record)
        return records

    def _run_one(self, case: Case) -> RunRecord:
        saved = self.db.load_reply(self.run_id, case.id)
        if saved is not None:
            return RunRecord(case, saved, reused=True)

        started = self._clock()
        try:
            reply = self.adapter.ask(case.question)
        except Exception as exc:  # noqa: BLE001 - a bot crash is a result, not our crash
            return RunRecord(case, None, error=f"{type(exc).__name__}: {exc}")
        if reply.latency_ms is None:
            reply = dataclasses.replace(reply, latency_ms=int((self._clock() - started) * 1000))
        self.db.save_reply(self.run_id, case.id, reply)
        return RunRecord(case, reply)

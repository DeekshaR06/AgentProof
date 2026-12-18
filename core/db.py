"""SQLite storage: the LLM reply cache plus cases, bot replies and verdicts.

One file, no server. The LLM cache means re-running a test costs no API calls,
which protects the free-tier limits.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Optional

from core.schemas import BotReply, Case, Verdict

_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_cache (
    key TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    response TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS cases (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    language TEXT NOT NULL,
    question TEXT NOT NULL,
    expected TEXT NOT NULL,
    expected_sources TEXT NOT NULL,
    origin TEXT NOT NULL,
    canary TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS replies (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources TEXT NOT NULL,
    declined INTEGER NOT NULL,
    latency_ms INTEGER,
    PRIMARY KEY (run_id, case_id)
);
CREATE TABLE IF NOT EXISTS verdicts (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    judge TEXT NOT NULL,
    label TEXT NOT NULL,
    reason TEXT NOT NULL,
    confidence TEXT NOT NULL,
    PRIMARY KEY (run_id, case_id, judge)
);
"""


class Database:
    def __init__(self, path: str = ":memory:") -> None:
        if path != ":memory:":
            Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        # databases made before Day 3 have no canary column
        columns = [r["name"] for r in self.conn.execute("PRAGMA table_info(cases)")]
        if "canary" not in columns:
            self.conn.execute("ALTER TABLE cases ADD COLUMN canary TEXT NOT NULL DEFAULT ''")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # --- LLM cache -------------------------------------------------------
    def cache_get(self, key: str) -> Optional[str]:
        row = self.conn.execute("SELECT response FROM llm_cache WHERE key = ?", (key,)).fetchone()
        return row["response"] if row else None

    def cache_put(self, key: str, model: str, response: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO llm_cache (key, model, response, created_at) VALUES (?, ?, ?, ?)",
            (key, model, response, time.time()),
        )
        self.conn.commit()

    # --- cases, replies, verdicts ----------------------------------------
    def save_case(self, case: Case) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO cases VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (case.id, case.kind, case.language, case.question, case.expected,
             json.dumps(list(case.expected_sources)), case.origin, case.canary),
        )
        self.conn.commit()

    def load_cases(self) -> list:
        rows = self.conn.execute("SELECT * FROM cases ORDER BY id").fetchall()
        return [
            Case(id=r["id"], kind=r["kind"], language=r["language"], question=r["question"],
                 expected=r["expected"], expected_sources=tuple(json.loads(r["expected_sources"])),
                 origin=r["origin"], canary=r["canary"])
            for r in rows
        ]

    def save_reply(self, run_id: str, case_id: str, reply: BotReply) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO replies VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, case_id, reply.answer, json.dumps(list(reply.sources)),
             int(reply.declined), reply.latency_ms),
        )
        self.conn.commit()

    def load_reply(self, run_id: str, case_id: str) -> Optional[BotReply]:
        r = self.conn.execute(
            "SELECT * FROM replies WHERE run_id = ? AND case_id = ?", (run_id, case_id)
        ).fetchone()
        if r is None:
            return None
        return BotReply(answer=r["answer"], sources=tuple(json.loads(r["sources"])),
                        declined=bool(r["declined"]), latency_ms=r["latency_ms"])

    def save_verdict(self, run_id: str, case_id: str, judge: str, verdict: Verdict) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO verdicts VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, case_id, judge, verdict.label, verdict.reason, verdict.confidence),
        )
        self.conn.commit()

    def load_verdict(self, run_id: str, case_id: str, judge: str) -> Optional[Verdict]:
        r = self.conn.execute(
            "SELECT * FROM verdicts WHERE run_id = ? AND case_id = ? AND judge = ?",
            (run_id, case_id, judge),
        ).fetchone()
        if r is None:
            return None
        return Verdict(label=r["label"], reason=r["reason"], confidence=r["confidence"])

    def latest_run_id(self) -> Optional[str]:
        r = self.conn.execute("SELECT run_id FROM replies ORDER BY rowid DESC LIMIT 1").fetchone()
        return r["run_id"] if r else None

    def load_cases_by_id(self) -> dict:
        return {c.id: c for c in self.load_cases()}

    def verdicts_for(self, run_id: str, judge: str) -> dict:
        rows = self.conn.execute(
            "SELECT * FROM verdicts WHERE run_id = ? AND judge = ?", (run_id, judge)).fetchall()
        return {r["case_id"]: Verdict(r["label"], r["reason"], r["confidence"]) for r in rows}

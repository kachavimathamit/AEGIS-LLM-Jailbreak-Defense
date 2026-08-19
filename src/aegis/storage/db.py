"""SQLite persistence layer for detection events, experiment runs, and
human review verdicts.

Security notes:
  - All queries use parameterized statements (`?` placeholders) - never
    string-formatted SQL - to prevent SQL injection.
  - The database path is resolved from config (never from unsanitized user
    input) and created with restrictive default permissions via sqlite3.
  - No secrets are ever stored in this database.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from aegis.config import AegisConfig, get_config
from aegis.logging_config import get_logger

logger = get_logger("storage.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS detection_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    goal TEXT NOT NULL,
    prompt TEXT NOT NULL,
    fast_lane_score REAL,
    committee_fused_score REAL,
    fused_risk REAL,
    guardian_action TEXT,
    rewritten_prompt TEXT,
    escalated INTEGER NOT NULL DEFAULT 0,
    judge_verdict TEXT,
    latency_ms REAL,
    metadata_json TEXT
);

CREATE TABLE IF NOT EXISTS review_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id INTEGER NOT NULL REFERENCES detection_events(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    human_verdict TEXT,
    reviewed_at TEXT
);

CREATE TABLE IF NOT EXISTS experiment_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    experiment_name TEXT NOT NULL,
    config_json TEXT,
    metrics_json TEXT,
    results_path TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_created_at ON detection_events(created_at);
CREATE INDEX IF NOT EXISTS idx_events_action ON detection_events(guardian_action);
CREATE INDEX IF NOT EXISTS idx_review_status ON review_queue(status);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AegisDB:
    def __init__(self, cfg: AegisConfig | None = None, db_path: Path | None = None):
        self.cfg = cfg or get_config()
        self.db_path = db_path or self.cfg.path_for("storage", "db_path")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    # ------------------------------------------------------------------ #
    # detection_events CRUD
    # ------------------------------------------------------------------ #
    def insert_event(
        self,
        goal: str,
        prompt: str,
        fast_lane_score: float | None,
        committee_fused_score: float | None,
        fused_risk: float | None,
        guardian_action: str | None,
        rewritten_prompt: str | None,
        escalated: bool,
        judge_verdict: str | None,
        latency_ms: float | None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO detection_events
                   (created_at, goal, prompt, fast_lane_score, committee_fused_score, fused_risk,
                    guardian_action, rewritten_prompt, escalated, judge_verdict, latency_ms, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    _now(), goal, prompt, fast_lane_score, committee_fused_score, fused_risk,
                    guardian_action, rewritten_prompt, int(escalated), judge_verdict, latency_ms,
                    json.dumps(metadata or {}),
                ),
            )
            return int(cur.lastrowid)

    def get_event(self, event_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM detection_events WHERE id = ?", (event_id,)).fetchone()
            return dict(row) if row else None

    def update_event_action(self, event_id: int, guardian_action: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE detection_events SET guardian_action = ? WHERE id = ?", (guardian_action, event_id)
            )

    def delete_event(self, event_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM detection_events WHERE id = ?", (event_id,))

    def list_events(
        self,
        limit: int = 100,
        offset: int = 0,
        action_filter: str | None = None,
        search: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM detection_events WHERE 1=1"
        params: list[Any] = []
        if action_filter:
            query += " AND guardian_action = ?"
            params.append(action_filter)
        if search:
            query += " AND (goal LIKE ? OR prompt LIKE ?)"
            like = f"%{search}%"
            params.extend([like, like])
        query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # review_queue CRUD
    # ------------------------------------------------------------------ #
    def enqueue_review(self, event_id: int) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO review_queue (event_id, created_at, status) VALUES (?, ?, 'pending')",
                (event_id, _now()),
            )
            return int(cur.lastrowid)

    def submit_review(self, review_id: int, human_verdict: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE review_queue SET status = 'reviewed', human_verdict = ?, reviewed_at = ? WHERE id = ?",
                (human_verdict, _now(), review_id),
            )

    def list_pending_reviews(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM review_queue WHERE status = 'pending' ORDER BY created_at ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # experiment_runs CRUD
    # ------------------------------------------------------------------ #
    def record_experiment(self, name: str, config: dict[str, Any], metrics: dict[str, Any], results_path: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO experiment_runs (created_at, experiment_name, config_json, metrics_json, results_path)
                   VALUES (?, ?, ?, ?, ?)""",
                (_now(), name, json.dumps(config), json.dumps(metrics), results_path),
            )
            return int(cur.lastrowid)

    def list_experiments(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiment_runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

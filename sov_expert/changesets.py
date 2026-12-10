"""Reusable SQLite atomic changeset store providing unlimited undo/redo for SOV Apps."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

Applier = Callable[[sqlite3.Connection, str, str, str, dict[str, Any] | None], None]

_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS agent_changesets (
    changeset_id TEXT PRIMARY KEY,
    scope TEXT NOT NULL DEFAULT '',
    actor TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK(status IN ('applied', 'undone')),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS changeset_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    changeset_id TEXT NOT NULL REFERENCES agent_changesets(changeset_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    entity_table TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    op_type TEXT NOT NULL CHECK(op_type IN ('INSERT', 'UPDATE', 'DELETE')),
    old_json TEXT,
    new_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_cs_scope ON agent_changesets(scope, status, created_at);
CREATE INDEX IF NOT EXISTS idx_cse_cs ON changeset_events(changeset_id, seq);
"""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ChangesetStore:
    """Thread-safe SQLite changeset log sharing one ACID transaction with the domain applier."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_DDL)

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def verify_applied(self, changeset_id: str, scope: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM agent_changesets WHERE changeset_id=? AND scope=? AND status='applied'",
                (changeset_id, scope),
            ).fetchone()
            return row is not None

    def record(
        self,
        *,
        scope: str,
        actor: str,
        tool_name: str,
        summary: str,
        events: list[dict[str, Any]],
        applier: Applier | None = None,
    ) -> dict[str, Any]:
        if not events:
            raise ValueError("Changeset must contain at least one event")
        cid = f"cs_{uuid.uuid4().hex[:16]}"
        ts = _now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if applier is not None:
                    for ev in events:
                        applier(
                            self._conn,
                            str(ev["entity_table"]),
                            str(ev["entity_id"]),
                            str(ev["op_type"]),
                            ev.get("new_value"),
                        )
                self._conn.execute(
                    "DELETE FROM agent_changesets WHERE scope=? AND status='undone'", (scope,)
                )
                self._conn.execute(
                    "INSERT INTO agent_changesets VALUES (?, ?, ?, ?, ?, 'applied', ?)",
                    (cid, scope, actor, tool_name, summary[:300], ts),
                )
                for seq, ev in enumerate(events):
                    self._conn.execute(
                        "INSERT INTO changeset_events "
                        "(changeset_id, seq, entity_table, entity_id, op_type, old_json, new_json) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            cid,
                            seq,
                            str(ev["entity_table"]),
                            str(ev["entity_id"]),
                            str(ev["op_type"]),
                            json.dumps(ev["old_value"])
                            if ev.get("old_value") is not None
                            else None,
                            json.dumps(ev["new_value"])
                            if ev.get("new_value") is not None
                            else None,
                        ),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return {"changeset_id": cid, "scope": scope, "status": "applied", "events": len(events)}

    def _replay_scope(
        self, scope: str, *, direction: str, applier: Applier
    ) -> dict[str, Any] | None:
        if direction not in ("undo", "redo"):
            raise ValueError(f"Invalid replay direction: {direction!r}")
        want_status, new_status = (
            ("applied", "undone") if direction == "undo" else ("undone", "applied")
        )
        pick_order = "DESC" if direction == "undo" else "ASC"
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    f"SELECT * FROM agent_changesets WHERE scope=? AND status=? "
                    f"ORDER BY rowid {pick_order} LIMIT 1",
                    (scope, want_status),
                ).fetchone()
                if row is None:
                    self._conn.execute("ROLLBACK")
                    return None
                cid = str(row["changeset_id"])
                evs = self._conn.execute(
                    f"SELECT entity_table, entity_id, op_type, old_json, new_json "
                    f"FROM changeset_events WHERE changeset_id=? ORDER BY seq {pick_order}",
                    (cid,),
                ).fetchall()
                for ev in evs:
                    op = str(ev["op_type"])
                    old_v = json.loads(ev["old_json"]) if ev["old_json"] is not None else None
                    new_v = json.loads(ev["new_json"]) if ev["new_json"] is not None else None
                    if direction == "undo":
                        inv = {"INSERT": "DELETE", "DELETE": "INSERT", "UPDATE": "UPDATE"}[op]
                        applier(
                            self._conn, str(ev["entity_table"]), str(ev["entity_id"]), inv, old_v
                        )
                    else:
                        applier(
                            self._conn, str(ev["entity_table"]), str(ev["entity_id"]), op, new_v
                        )
                cur = self._conn.execute(
                    "UPDATE agent_changesets SET status=? WHERE changeset_id=? AND status=?",
                    (new_status, cid, want_status),
                )
                if cur.rowcount != 1:
                    raise RuntimeError(f"Changeset CAS conflict for {cid}")
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return {
            "changeset_id": cid,
            "scope": str(row["scope"]),
            "summary": str(row["summary"]),
            "status": new_status,
            "events_replayed": len(evs),
        }

    def undo_last(self, scope: str, *, applier: Applier) -> dict[str, Any] | None:
        return self._replay_scope(scope, direction="undo", applier=applier)

    def redo_next(self, scope: str, *, applier: Applier) -> dict[str, Any] | None:
        return self._replay_scope(scope, direction="redo", applier=applier)

    def list_history(self, scope: str, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.changeset_id, c.scope, c.actor, c.tool_name, c.summary, c.status, "
                "c.created_at, COUNT(e.event_id) AS event_count "
                "FROM agent_changesets c LEFT JOIN changeset_events e ON e.changeset_id=c.changeset_id "
                "WHERE c.scope=? GROUP BY c.changeset_id ORDER BY c.rowid DESC LIMIT ?",
                (scope, max(1, int(limit))),
            ).fetchall()
            return [dict(r) for r in rows]

"""Separated SQLite + FTS5 runtime state (memory, transcripts, audit log, confirmations)."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MAX_BRIEF_BYTES = 2048
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    expert_id TEXT NOT NULL, key TEXT NOT NULL, content TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    UNIQUE(expert_id, key)
);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    key, content, tags, content='memories', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, key, content, tags) VALUES (new.id, new.key, new.content, new.tags);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, key, content, tags)
    VALUES ('delete', old.id, old.key, old.content, old.tags);
END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, key, content, tags)
    VALUES ('delete', old.id, old.key, old.content, old.tags);
    INSERT INTO memories_fts(rowid, key, content, tags) VALUES (new.id, new.key, new.content, new.tags);
END;
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY, expert_id TEXT NOT NULL, active_lane TEXT NOT NULL,
    summary_brief TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS transcripts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    role TEXT NOT NULL, lane TEXT NOT NULL, content TEXT NOT NULL,
    tool_calls_json TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, expert_id TEXT NOT NULL,
    session_id TEXT NOT NULL, lane TEXT NOT NULL, tool_name TEXT NOT NULL,
    data_class TEXT NOT NULL, decision TEXT NOT NULL, args_sha256 TEXT NOT NULL,
    ticket_id TEXT, detail TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS confirmations (
    ticket_id TEXT PRIMARY KEY, expert_id TEXT NOT NULL, session_id TEXT NOT NULL,
    tool_name TEXT NOT NULL, args_sha256 TEXT NOT NULL, summary TEXT NOT NULL,
    status TEXT NOT NULL, created_at TEXT NOT NULL, resolved_at TEXT,
    resolved_by TEXT, note TEXT NOT NULL DEFAULT ''
);
"""


class StateError(ValueError):
    """Raised on invalid state separation or ticket state violations."""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _safe_fts_query(query: str) -> str:
    tokens = _TOKEN_RE.findall(query)
    return " OR ".join(f'"{t}"*' for t in tokens[:16]) if tokens else ""


def assert_outside_pack(db_path: Path, pack_root: Path | None) -> None:
    if pack_root is None:
        return
    try:
        db_path.resolve().relative_to(pack_root.resolve())
    except ValueError:
        return
    raise StateError(f"Runtime state DB ({db_path}) must not live inside pack ({pack_root})")


class StateStore:
    """SQLite+FTS5 state backend strictly separated from immutable Expert Packs."""

    def __init__(self, db_path: str | Path, pack_root: Path | None = None) -> None:
        self.db_path = Path(db_path)
        assert_outside_pack(self.db_path, pack_root)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def add_memory(self, expert_id: str, key: str, content: str, tags: str = "") -> dict[str, Any]:
        now, clean_key = _now_iso(), key.strip()
        with self._conn:
            self._conn.execute(
                "INSERT INTO memories(expert_id, key, content, tags, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(expert_id, key) DO UPDATE SET "
                "content=excluded.content, tags=excluded.tags, updated_at=excluded.updated_at",
                (expert_id, clean_key, content.strip(), tags.strip(), now, now),
            )
        row = self._conn.execute(
            "SELECT * FROM memories WHERE expert_id=? AND key=?", (expert_id, clean_key)
        ).fetchone()
        return dict(row)

    def search_memory(self, expert_id: str, query: str, limit: int = 10) -> list[dict[str, Any]]:
        fts = _safe_fts_query(query)
        if not fts:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE expert_id=? ORDER BY updated_at DESC LIMIT ?",
                (expert_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        rows = self._conn.execute(
            "SELECT m.* FROM memories m JOIN memories_fts f ON f.rowid = m.id "
            "WHERE m.expert_id = ? AND memories_fts MATCH ? ORDER BY bm25(memories_fts) LIMIT ?",
            (expert_id, fts, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def export_memories_markdown(self, expert_id: str) -> str:
        rows = self._conn.execute(
            "SELECT key, content, tags, updated_at FROM memories WHERE expert_id=? ORDER BY key",
            (expert_id,),
        ).fetchall()
        lines = [f"# Expert Memory Export: {expert_id}", ""]
        for r in rows:
            tag = f" `{r['tags']}`" if r["tags"] else ""
            lines.extend([f"## {r['key']}{tag}", f"_Updated: {r['updated_at']}_", "", r["content"], ""])
        return "\n".join(lines).strip() + "\n"

    def create_session(
        self, expert_id: str, active_lane: str, session_id: str | None = None
    ) -> dict[str, Any]:
        sid, now = session_id or f"ses_{uuid.uuid4().hex[:12]}", _now_iso()
        with self._conn:
            self._conn.execute(
                "INSERT INTO sessions(session_id, expert_id, active_lane, summary_brief, "
                "created_at, updated_at) VALUES (?, ?, ?, '', ?, ?)",
                (sid, expert_id, active_lane, now, now),
            )
        return self.get_session(sid)

    def get_session(self, session_id: str) -> dict[str, Any]:
        row = self._conn.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        if row is None:
            raise StateError(f"Unknown session: {session_id}")
        return dict(row)

    def append_turn(
        self, session_id: str, role: str, lane: str, content: str,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> int:
        now = _now_iso()
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO transcripts(session_id, role, lane, content, tool_calls_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, role, lane, content, json.dumps(tool_calls or [], sort_keys=True), now),
            )
            self._conn.execute("UPDATE sessions SET updated_at=? WHERE session_id=?", (now, session_id))
            return int(cur.lastrowid or 0)

    def get_turns(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM (SELECT * FROM transcripts WHERE session_id=? ORDER BY id DESC LIMIT ?) "
            "ORDER BY id ASC",
            (session_id, limit),
        ).fetchall()
        return [{**dict(r), "tool_calls": json.loads(r["tool_calls_json"])} for r in rows]

    def build_handoff_brief(self, session_id: str, max_bytes: int = MAX_BRIEF_BYTES) -> str:
        """Build compact Session Brief + MCP handle (never dumps raw full transcript)."""
        sess = self.get_session(session_id)
        lines = [
            f"Session Handle: {session_id} (use expert.session_history & expert.memory_search)",
            f"Expert: {sess['expert_id']} | Previous Lane: {sess['active_lane']}",
            "Recent Turn Highlights:",
        ]
        for t in self.get_turns(session_id, limit=6):
            lines.append(f"- [{t['role']}/{t['lane']}] {' '.join(str(t['content']).split())[:180]}")
        text = "\n".join(lines)
        encoded = text.encode("utf-8")
        if len(encoded) > max_bytes:
            return encoded[: max_bytes - 3].decode("utf-8", errors="ignore") + "..."
        return text

    def update_session_lane(self, session_id: str, new_lane: str) -> dict[str, Any]:
        brief, now = self.build_handoff_brief(session_id), _now_iso()
        with self._conn:
            self._conn.execute(
                "UPDATE sessions SET active_lane=?, summary_brief=?, updated_at=? WHERE session_id=?",
                (new_lane, brief, now, session_id),
            )
        return self.get_session(session_id)

    def record_audit(
        self, *, expert_id: str, session_id: str, lane: str, tool_name: str,
        data_class: str, decision: str, args_sha256: str,
        ticket_id: str | None = None, detail: str = "",
    ) -> int:
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO audit_log(ts, expert_id, session_id, lane, tool_name, data_class, "
                "decision, args_sha256, ticket_id, detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (_now_iso(), expert_id, session_id, lane, tool_name, data_class,
                 decision, args_sha256, ticket_id, detail),
            )
            return int(cur.lastrowid or 0)

    def tail_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def create_confirmation(
        self, *, expert_id: str, session_id: str, tool_name: str, args_sha256: str, summary: str
    ) -> dict[str, Any]:
        tid = f"cfm_{uuid.uuid4().hex[:12]}"
        with self._conn:
            self._conn.execute(
                "INSERT INTO confirmations(ticket_id, expert_id, session_id, tool_name, "
                "args_sha256, summary, status, created_at) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)",
                (tid, expert_id, session_id, tool_name, args_sha256, summary, _now_iso()),
            )
        return self.get_confirmation(tid)

    def get_confirmation(self, ticket_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT * FROM confirmations WHERE ticket_id=?", (ticket_id,)
        ).fetchone()
        if row is None:
            raise StateError(f"Unknown confirmation ticket: {ticket_id}")
        return dict(row)

    def list_confirmations(self, status: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM confirmations WHERE status=? ORDER BY created_at DESC" if status else (
            "SELECT * FROM confirmations ORDER BY created_at DESC"
        )
        rows = self._conn.execute(sql, (status,) if status else ()).fetchall()
        return [dict(r) for r in rows]

    def resolve_confirmation(
        self, ticket_id: str, decision: str, *, resolved_by: str, note: str = ""
    ) -> dict[str, Any]:
        if decision not in ("approved", "denied") or not resolved_by.strip():
            raise StateError("Invalid confirmation resolution")
        with self._conn:
            cur = self._conn.execute(
                "UPDATE confirmations SET status=?, resolved_at=?, resolved_by=?, note=? "
                "WHERE ticket_id=? AND status='pending'",
                (decision, _now_iso(), resolved_by.strip(), note.strip(), ticket_id),
            )
            if cur.rowcount != 1:
                raise StateError(f"Ticket {ticket_id} is not pending or does not exist")
        return self.get_confirmation(ticket_id)

    def consume_confirmation(
        self, ticket_id: str, *, expert_id: str, tool_name: str, args_sha256: str
    ) -> bool:
        """Atomically consume a single-use approved confirmation matching tool & args digest."""
        with self._conn:
            cur = self._conn.execute(
                "UPDATE confirmations SET status='consumed' "
                "WHERE ticket_id=? AND expert_id=? AND tool_name=? AND args_sha256=? AND status='approved'",
                (ticket_id, expert_id, tool_name, args_sha256),
            )
            return cur.rowcount == 1

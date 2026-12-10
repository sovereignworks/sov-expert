"""Separated SQLite + FTS5 runtime state with hierarchical work-product scoping."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sov_expert.history import safe_tool_name

MAX_BRIEF_BYTES = 2048
DEFAULT_TICKET_TTL_S = 900
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_SCOPE_SEG_RE = re.compile(r"^[a-z0-9][a-z0-9:_-]{0,63}$")

_MEM_TABLE_DDL = (
    "CREATE TABLE IF NOT EXISTS memories ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, expert_id TEXT NOT NULL, scope TEXT NOT NULL DEFAULT '', "
    "key TEXT NOT NULL, content TEXT NOT NULL, tags TEXT NOT NULL DEFAULT '', "
    "created_at TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE(expert_id, scope, key))"
)
_MEM_TRIGGER_DDLS = (
    "CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN "
    "INSERT INTO memories_fts(rowid, key, content, tags) VALUES (new.id, new.key, new.content, new.tags); END",
    "CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN "
    "INSERT INTO memories_fts(memories_fts, rowid, key, content, tags) "
    "VALUES ('delete', old.id, old.key, old.content, old.tags); END",
    "CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN "
    "INSERT INTO memories_fts(memories_fts, rowid, key, content, tags) "
    "VALUES ('delete', old.id, old.key, old.content, old.tags); "
    "INSERT INTO memories_fts(rowid, key, content, tags) VALUES (new.id, new.key, new.content, new.tags); END",
)
_SCHEMA_SQL = (
    "PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;\n"
    + _MEM_TABLE_DDL
    + ";\n"
    + "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5("
    "key, content, tags, content='memories', content_rowid='id');\n"
    + ";\n".join(_MEM_TRIGGER_DDLS)
    + ";\n"
    + """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY, expert_id TEXT NOT NULL, scope TEXT NOT NULL DEFAULT '', active_lane TEXT NOT NULL,
    pack_sha256 TEXT NOT NULL DEFAULT '', summary_brief TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS transcripts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    role TEXT NOT NULL, lane TEXT NOT NULL, content TEXT NOT NULL,
    tool_calls_json TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, expert_id TEXT NOT NULL, scope TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL, lane TEXT NOT NULL, tool_name TEXT NOT NULL, data_class TEXT NOT NULL,
    decision TEXT NOT NULL, args_sha256 TEXT NOT NULL, ticket_id TEXT, detail TEXT NOT NULL DEFAULT '');
CREATE TRIGGER IF NOT EXISTS audit_log_no_update BEFORE UPDATE ON audit_log BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_log_no_delete BEFORE DELETE ON audit_log BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TABLE IF NOT EXISTS confirmations (
    ticket_id TEXT PRIMARY KEY, expert_id TEXT NOT NULL, session_id TEXT NOT NULL, tool_name TEXT NOT NULL,
    args_json TEXT NOT NULL, args_sha256 TEXT NOT NULL, summary TEXT NOT NULL, status TEXT NOT NULL,
    created_at TEXT NOT NULL, expires_at TEXT NOT NULL, resolved_at TEXT, resolved_by TEXT,
    note TEXT NOT NULL DEFAULT '');
"""
)


class StateError(ValueError):
    """Raised on invalid state separation, scope syntax, ownership mismatch, or ticket violations."""


def _now() -> datetime:
    return datetime.now(UTC)


def _safe_fts_query(query: str) -> str:
    tokens = _TOKEN_RE.findall(query)
    return " OR ".join(f'"{t}"*' for t in tokens[:16]) if tokens else ""


def normalize_scope(scope: str = "") -> str:
    clean = scope.strip().strip("/").lower()
    if not clean:
        return ""
    parts = clean.split("/")
    if len(parts) > 6 or any(_SCOPE_SEG_RE.fullmatch(p) is None for p in parts):
        raise StateError(f"Invalid work-product scope: {scope!r}")
    return "/".join(parts)


def scope_ancestors(scope: str = "") -> list[str]:
    norm = normalize_scope(scope)
    parts = norm.split("/") if norm else []
    return [""] + ["/".join(parts[: i + 1]) for i in range(len(parts))]


def assert_outside_packs(db_path: Path, pack_roots: Sequence[Path]) -> None:
    resolved_db = db_path.resolve()
    for root in pack_roots:
        if resolved_db.is_relative_to(root.resolve()):
            raise StateError(f"Runtime state DB ({db_path}) must not live inside pack ({root})")


class StateStore:
    """SQLite+FTS5 state backend strictly separated from immutable Expert Packs."""

    def __init__(
        self, db_path: str | Path, pack_root: Path | None = None, pack_roots: Sequence[Path] = ()
    ) -> None:
        self.db_path = Path(db_path)
        assert_outside_packs(
            self.db_path, [*pack_roots, *([pack_root] if pack_root is not None else [])]
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        try:
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_v1_if_needed()
        except Exception:
            self._conn.close()
            raise

    def _table_columns(self, table: str) -> set[str]:
        return {str(r["name"]) for r in self._conn.execute(f"PRAGMA table_info({table})")}

    def _needs_v1_migration(self) -> bool:
        if self._conn.execute("SELECT 1 FROM sqlite_master WHERE name='memories_v1'").fetchone():
            return True
        return any(
            "scope" not in self._table_columns(t) for t in ("sessions", "audit_log", "memories")
        )

    def _migrate_v1_if_needed(self) -> None:
        # Fast unlocked pre-check so read-only CLI commands don't contend for a write lock on v1.1 DBs.
        if not self._needs_v1_migration():
            return
        # Uses default legacy isolation_level where explicit BEGIN IMMEDIATE starts an atomic write tx.
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            if self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name='memories_v1'"
            ).fetchone():
                raise StateError(
                    "Interrupted migration detected: table memories_v1 exists. "
                    "Inspect memories_v1 and recover rows into memories before dropping memories_v1."
                )
            for tbl in ("sessions", "audit_log"):
                if "scope" not in self._table_columns(tbl):
                    self._conn.execute(
                        f"ALTER TABLE {tbl} ADD COLUMN scope TEXT NOT NULL DEFAULT ''"
                    )
            if "scope" not in self._table_columns("memories"):
                for stmt in (
                    "DROP TRIGGER IF EXISTS memories_ai",
                    "DROP TRIGGER IF EXISTS memories_ad",
                    "DROP TRIGGER IF EXISTS memories_au",
                    "ALTER TABLE memories RENAME TO memories_v1",
                    _MEM_TABLE_DDL,
                    "INSERT INTO memories(id, expert_id, scope, key, content, tags, created_at, updated_at)"
                    " SELECT id, expert_id, '', key, content, tags, created_at, updated_at FROM memories_v1",
                    "DROP TABLE memories_v1",
                    *_MEM_TRIGGER_DDLS,
                    "INSERT INTO memories_fts(memories_fts) VALUES('rebuild')",
                ):
                    self._conn.execute(stmt)
            self._conn.execute("COMMIT")
        except Exception:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, *_: object) -> None:
        self._conn.close()

    def close(self) -> None:
        self._conn.close()

    def tail_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def add_memory(
        self, expert_id: str, key: str, content: str, tags: str = "", *, scope: str = ""
    ) -> dict[str, Any]:
        now, ck, ns = _now().isoformat(), key.strip(), normalize_scope(scope)
        with self._conn:
            self._conn.execute(
                "INSERT INTO memories(expert_id, scope, key, content, tags, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(expert_id, scope, key) DO UPDATE SET "
                "content=excluded.content, tags=excluded.tags, updated_at=excluded.updated_at",
                (expert_id, ns, ck, content.strip(), tags.strip(), now, now),
            )
        return dict(
            self._conn.execute(
                "SELECT * FROM memories WHERE expert_id=? AND scope=? AND key=?",
                (expert_id, ns, ck),
            ).fetchone()
        )

    def search_memory(
        self, expert_id: str, query: str, limit: int = 10, *, scope: str = ""
    ) -> list[dict[str, Any]]:
        anc = scope_ancestors(scope)
        ph, fts = ",".join("?" for _ in anc), _safe_fts_query(query)
        if not fts:
            sql = (
                f"SELECT * FROM memories WHERE expert_id=? AND scope IN ({ph}) "
                "ORDER BY length(scope) DESC, updated_at DESC LIMIT ?"
            )
            params: list[Any] = [expert_id, *anc, limit]
        else:
            sql = (
                f"SELECT m.* FROM memories m JOIN memories_fts f ON f.rowid = m.id "
                f"WHERE m.expert_id=? AND m.scope IN ({ph}) AND memories_fts MATCH ? "
                "ORDER BY length(m.scope) DESC, bm25(memories_fts) LIMIT ?"
            )
            params = [expert_id, *anc, fts, limit]
        return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def export_memories_markdown(self, expert_id: str, *, scope: str | None = None) -> str:
        anc = scope_ancestors(scope) if scope is not None else None
        where = (
            f"expert_id=? AND scope IN ({','.join('?' for _ in anc)})"
            if anc is not None
            else "expert_id=?"
        )
        rows = self._conn.execute(
            f"SELECT scope, key, content, tags, updated_at FROM memories WHERE {where} ORDER BY scope, key",
            [expert_id, *anc] if anc is not None else [expert_id],
        ).fetchall()
        lines = [f"# Expert Memory Export: {expert_id}", ""]
        for r in rows:
            sc, tag = (
                (f" [{r['scope']}]" if r["scope"] else ""),
                (f" `{r['tags']}`" if r["tags"] else ""),
            )
            lines.extend(
                [f"## {r['key']}{sc}{tag}", f"_Updated: {r['updated_at']}_", "", r["content"], ""]
            )
        return "\n".join(lines).strip() + "\n"

    def create_session(
        self,
        expert_id: str,
        active_lane: str,
        *,
        pack_sha256: str = "",
        session_id: str | None = None,
        scope: str = "",
    ) -> dict[str, Any]:
        sid, now, ns = (
            session_id or f"ses_{uuid.uuid4().hex[:12]}",
            _now().isoformat(),
            normalize_scope(scope),
        )
        with self._conn:
            self._conn.execute(
                "INSERT INTO sessions(session_id, expert_id, scope, active_lane, pack_sha256, "
                "summary_brief, created_at, updated_at) VALUES (?, ?, ?, ?, ?, '', ?, ?)",
                (sid, expert_id, ns, active_lane, pack_sha256, now, now),
            )
        return self.get_session(sid)

    def get_session(
        self, session_id: str, *, expected_expert_id: str | None = None
    ) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE session_id=?", (session_id,)
        ).fetchone()
        if row is None:
            raise StateError(f"Unknown session: {session_id}")
        if expected_expert_id is not None and row["expert_id"] != expected_expert_id:
            raise StateError(f"Session {session_id} belongs to another expert")
        return dict(row)

    def append_turn(
        self,
        session_id: str,
        role: str,
        lane: str,
        content: str,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> int:
        now = _now().isoformat()
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO transcripts(session_id, role, lane, content, tool_calls_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    role,
                    lane,
                    content,
                    json.dumps(tool_calls or [], sort_keys=True),
                    now,
                ),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at=? WHERE session_id=?", (now, session_id)
            )
            return int(cur.lastrowid or 0)

    def get_turns(
        self, session_id: str, limit: int = 20, *, expected_expert_id: str | None = None
    ) -> list[dict[str, Any]]:
        self.get_session(session_id, expected_expert_id=expected_expert_id)
        rows = self._conn.execute(
            "SELECT * FROM (SELECT * FROM transcripts WHERE session_id=? ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
            (session_id, limit),
        ).fetchall()
        return [
            {
                **{k: v for k, v in dict(r).items() if k != "tool_calls_json"},
                "tool_calls": json.loads(r["tool_calls_json"]),
            }
            for r in rows
        ]

    def build_handoff_brief(self, session_id: str, max_bytes: int = MAX_BRIEF_BYTES) -> str:
        sess = self.get_session(session_id)
        highlights: list[str] = []
        for t in self.get_turns(session_id, limit=6):
            names = [
                safe_tool_name(tc.get("tool"))
                for tc in (t.get("tool_calls") or [])
                if isinstance(tc, dict) and tc.get("tool")
            ]
            tool_tag = f" tools=[{', '.join(names[:6])}]" if names else ""
            snippet = " ".join(str(t["content"]).split())[:180]
            highlights.append(f"- [{t['role']}/{t['lane']}{tool_tag}] {snippet}")
        lines = [
            f"Session Handle: {session_id} | Scope: {sess['scope'] or 'global'}",
            f"Expert: {sess['expert_id']} | Previous Lane: {sess['active_lane']}",
            "Recent Turn Highlights:",
            *highlights,
        ]
        enc = "\n".join(lines).encode()
        return (
            (enc[: max_bytes - 3].decode("utf-8", errors="ignore") + "...")
            if len(enc) > max_bytes
            else enc.decode()
        )

    def update_session_lane(self, session_id: str, new_lane: str) -> dict[str, Any]:
        brief, now = self.build_handoff_brief(session_id), _now().isoformat()
        with self._conn:
            self._conn.execute(
                "UPDATE sessions SET active_lane=?, summary_brief=?, updated_at=? WHERE session_id=?",
                (new_lane, brief, now, session_id),
            )
        return self.get_session(session_id)

    def record_audit(
        self,
        *,
        expert_id: str,
        session_id: str,
        lane: str,
        tool_name: str,
        data_class: str,
        decision: str,
        args_sha256: str,
        ticket_id: str | None = None,
        detail: str = "",
        scope: str = "",
    ) -> int:
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO audit_log(ts, expert_id, scope, session_id, lane, tool_name, data_class, "
                "decision, args_sha256, ticket_id, detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    _now().isoformat(),
                    expert_id,
                    scope,
                    session_id,
                    lane,
                    tool_name,
                    data_class,
                    decision,
                    args_sha256,
                    ticket_id,
                    detail,
                ),
            )
            return int(cur.lastrowid or 0)

    def create_confirmation(
        self,
        *,
        expert_id: str,
        session_id: str,
        tool_name: str,
        args_json: str,
        args_sha256: str,
        summary: str,
        ttl_s: int = DEFAULT_TICKET_TTL_S,
    ) -> dict[str, Any]:
        tid, now = f"cfm_{uuid.uuid4().hex[:12]}", _now()
        exp = (now + timedelta(seconds=ttl_s)).isoformat()
        with self._conn:
            self._conn.execute(
                "INSERT INTO confirmations(ticket_id, expert_id, session_id, tool_name, args_json, "
                "args_sha256, summary, status, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)",
                (
                    tid,
                    expert_id,
                    session_id,
                    tool_name,
                    args_json,
                    args_sha256,
                    summary,
                    now.isoformat(),
                    exp,
                ),
            )
        return self.get_confirmation(tid)

    def get_confirmation(self, ticket_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT * FROM confirmations WHERE ticket_id=?", (ticket_id,)
        ).fetchone()
        if row is None:
            raise StateError(f"Unknown confirmation ticket: {ticket_id}")
        return {**dict(row), "args": json.loads(row["args_json"])}

    def list_confirmations(self, status: str | None = None) -> list[dict[str, Any]]:
        sql = (
            "SELECT * FROM confirmations "
            + ("WHERE status=? " if status else "")
            + "ORDER BY created_at DESC"
        )
        rows = self._conn.execute(sql, (status,) if status else ()).fetchall()
        return [{**dict(r), "args": json.loads(r["args_json"])} for r in rows]

    def resolve_confirmation(
        self, ticket_id: str, decision: str, *, resolved_by: str, note: str = ""
    ) -> dict[str, Any]:
        if decision not in ("approved", "denied") or not resolved_by.strip():
            raise StateError("Invalid confirmation resolution")
        now = _now().isoformat()
        with self._conn:
            cur = self._conn.execute(
                "UPDATE confirmations SET status=?, resolved_at=?, resolved_by=?, note=? "
                "WHERE ticket_id=? AND status='pending' AND expires_at > ?",
                (decision, now, resolved_by.strip(), note.strip(), ticket_id, now),
            )
            if cur.rowcount != 1:
                raise StateError(f"Ticket {ticket_id} is not pending, expired, or missing")
            row = self._conn.execute(
                "SELECT * FROM confirmations WHERE ticket_id=?", (ticket_id,)
            ).fetchone()
            srow = self._conn.execute(
                "SELECT scope FROM sessions WHERE session_id=?", (row["session_id"],)
            ).fetchone()
            scope = str(srow["scope"]) if srow is not None else ""
            self._conn.execute(
                "INSERT INTO audit_log(ts, expert_id, scope, session_id, lane, tool_name, data_class, "
                "decision, args_sha256, ticket_id, detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    now,
                    row["expert_id"],
                    scope,
                    row["session_id"],
                    f"human:{resolved_by.strip()}",
                    row["tool_name"],
                    "confirmation",
                    f"CONFIRMATION_{decision.upper()}",
                    row["args_sha256"],
                    ticket_id,
                    note.strip(),
                ),
            )
        return self.get_confirmation(ticket_id)

    def consume_confirmation(
        self, ticket_id: str, *, expert_id: str, session_id: str, tool_name: str, args_sha256: str
    ) -> bool:
        now = _now().isoformat()
        with self._conn:
            cur = self._conn.execute(
                "UPDATE confirmations SET status='consumed' WHERE ticket_id=? AND expert_id=? "
                "AND session_id=? AND tool_name=? AND args_sha256=? AND status='approved' AND expires_at > ?",
                (ticket_id, expert_id, session_id, tool_name, args_sha256, now),
            )
            return cur.rowcount == 1

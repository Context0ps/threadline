"""SQLite runtime: source-of-truth state, append-only versions, and audit events."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any


class SessionConflictError(RuntimeError):
    pass


class SessionNotFoundError(KeyError):
    pass


def _is_single_valued_slot(
    predicate: str, value_kind: str | None,
    entity1: str | None, entity2: str | None,
    qualifier1: str | None, qualifier2: str | None
) -> bool:
    """Check if this fact slot should auto-link (single-valued) or remain distinct (multi-valued)."""
    # Multi-valued kinds never auto-link
    MULTI_VALUED_KINDS = {"preference", "event", "assistant_statement", "assistant_info"}
    if value_kind in MULTI_VALUED_KINDS:
        return False
    
    # Single-valued predicates
    SINGLE_VALUED_PREDICATES = {
        "count", "quantity", "number", "size", "amount",
        "date", "deadline", "start_date", "end_date",
        "location", "city", "country", "address",
        "status", "state", "phase",
        "name", "title", "role", "position",
        "owner", "manager", "lead",
        "version", "model", "type",
    }
    if predicate.lower() not in SINGLE_VALUED_PREDICATES:
        # Not in single-valued predicate allowlist
        return False
    
    # Different entities => don't link
    if entity1 and entity2 and entity1.lower() != entity2.lower():
        return False
    
    # Different qualifiers => don't link
    if qualifier1 and qualifier2:
        q1_norm = " ".join(str(qualifier1).lower().split())
        q2_norm = " ".join(str(qualifier2).lower().split())
        if q1_norm != q2_norm:
            return False
    
    return True


class Runtime:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "threadline.db"
        with closing(self._connect()) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, created_at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS versions (
                    session_id TEXT NOT NULL, version INTEGER NOT NULL, state_json TEXT NOT NULL,
                    created_at REAL NOT NULL, PRIMARY KEY(session_id, version));
                CREATE TABLE IF NOT EXISTS heads (session_id TEXT PRIMARY KEY, version INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, version INTEGER,
                    kind TEXT NOT NULL, payload_json TEXT NOT NULL, created_at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS memory_facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    value TEXT NOT NULL,
                    observed_at REAL NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('active', 'superseded')),
                    superseded_by INTEGER,
                    created_at REAL NOT NULL,
                    evidence TEXT NOT NULL DEFAULT '',
                    observed_on TEXT NOT NULL DEFAULT '',
                    source_role TEXT NOT NULL DEFAULT 'user',
                    entity TEXT,
                    qualifier TEXT,
                    value_kind TEXT,
                    supersedes INTEGER,
                    FOREIGN KEY(session_id) REFERENCES sessions(id),
                    FOREIGN KEY(superseded_by) REFERENCES memory_facts(id),
                    FOREIGN KEY(supersedes) REFERENCES memory_facts(id));
                CREATE INDEX IF NOT EXISTS memory_facts_lookup
                    ON memory_facts(session_id, status, subject, predicate, observed_at DESC);
                CREATE TABLE IF NOT EXISTS ingestion_watermarks (
                    session_id TEXT NOT NULL,
                    source_session_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    ingested_at REAL NOT NULL,
                    PRIMARY KEY(session_id, source_session_id, chunk_index));
                """
            )
            self._ensure_memory_columns(conn)

    @staticmethod
    def _ensure_memory_columns(conn: sqlite3.Connection) -> None:
        """Add retention columns on databases created before evidence and dates were stored."""
        present = {row["name"] for row in conn.execute("PRAGMA table_info(memory_facts)")}
        additions = {
            "evidence": "TEXT NOT NULL DEFAULT ''",
            "observed_on": "TEXT NOT NULL DEFAULT ''",
            "source_role": "TEXT NOT NULL DEFAULT 'user'",
            "entity": "TEXT",
            "qualifier": "TEXT",
            "value_kind": "TEXT",
            "supersedes": "INTEGER",
        }
        for name, declaration in additions.items():
            if name not in present:
                conn.execute(f"ALTER TABLE memory_facts ADD COLUMN {name} {declaration}")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def create_session(self, session_id: str, state: dict[str, Any] | None = None) -> int:
        state = state or {"task": {}, "working_memory": {}}
        self._validate_state(state)
        now = time.time()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            exists = conn.execute("SELECT version FROM heads WHERE session_id=?", (session_id,)).fetchone()
            if exists:
                conn.execute("ROLLBACK")
                return int(exists["version"])
            conn.execute("INSERT INTO sessions VALUES (?, ?)", (session_id, now))
            conn.execute("INSERT INTO versions VALUES (?, 1, ?, ?)", (session_id, json.dumps(state), now))
            conn.execute("INSERT INTO heads VALUES (?, 1)", (session_id,))
            conn.execute("INSERT INTO events(session_id,version,kind,payload_json,created_at) VALUES(?,?,?,?,?)",
                         (session_id, 1, "created", "{}", now))
            conn.execute("COMMIT")
        return 1

    def read(self, session_id: str) -> tuple[dict[str, Any], int]:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT versions.state_json, heads.version FROM heads JOIN versions "
                "ON versions.session_id=heads.session_id AND versions.version=heads.version "
                "WHERE heads.session_id=?", (session_id,)
            ).fetchone()
        if row is None:
            raise SessionNotFoundError(session_id)
        return json.loads(row["state_json"]), int(row["version"])

    def commit(self, session_id: str, state: dict[str, Any], expected_version: int) -> int:
        self._validate_state(state)
        now = time.time()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT version FROM heads WHERE session_id=?", (session_id,)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise SessionNotFoundError(session_id)
            current = int(row["version"])
            if current != expected_version:
                conn.execute("ROLLBACK")
                raise SessionConflictError(f"Expected v{expected_version}; session is at v{current}.")
            version = current + 1
            conn.execute("INSERT INTO versions VALUES (?, ?, ?, ?)", (session_id, version, json.dumps(state), now))
            conn.execute("UPDATE heads SET version=? WHERE session_id=?", (version, session_id))
            conn.execute("INSERT INTO events(session_id,version,kind,payload_json,created_at) VALUES(?,?,?,?,?)",
                         (session_id, version, "committed", "{}", now))
            conn.execute("COMMIT")
        return version

    def events(self, session_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT version,kind,payload_json,created_at FROM events WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
        return [{"version": row["version"], "kind": row["kind"], "payload": json.loads(row["payload_json"]), "created_at": row["created_at"]} for row in rows]

    def upsert_memory_fact(
        self, session_id: str, *, subject: str, predicate: str, value: str,
        source: str, confidence: float = 1.0, observed_at: float | None = None,
        operation: str = "assert", evidence: str = "", observed_on: str = "", source_role: str = "user",
        entity: str | None = None, qualifier: str | None = None, value_kind: str | None = None,
    ) -> dict[str, Any]:
        """Append a fact. ``assert`` keeps distinct values active; ``update`` supersedes them."""
        subject, predicate, value, source = (" ".join(part.split()) for part in (subject, predicate, value, source))
        evidence, observed_on = (" ".join(part.split()) for part in (evidence, observed_on))
        subject, predicate = subject.casefold(), predicate.casefold()
        operation, source_role = operation.strip().lower(), source_role.strip().lower()
        if entity is not None:
            entity = " ".join(entity.split())
        if qualifier is not None:
            qualifier = " ".join(qualifier.split())
        if value_kind is not None:
            value_kind = value_kind.strip().lower()
        if not all((subject, predicate, value, source)):
            raise ValueError("Memory facts require non-empty subject, predicate, value, and source.")
        if operation not in {"assert", "update"}:
            raise ValueError("Memory fact operation must be assert or update.")
        if source_role not in {"user", "assistant"}:
            raise ValueError("Memory fact source_role must be user or assistant.")
        if len(subject) > 200 or len(predicate) > 200 or len(value) > 2_000 or len(source) > 300 or len(evidence) > 500 or len(observed_on) > 80:
            raise ValueError("Memory fact fields exceed their bounded storage limits.")
        if entity and len(entity) > 300:
            raise ValueError("Memory fact entity exceeds bounded storage limit.")
        if qualifier and len(qualifier) > 300:
            raise ValueError("Memory fact qualifier exceeds bounded storage limit.")
        if value_kind and len(value_kind) > 50:
            raise ValueError("Memory fact value_kind exceeds bounded storage limit.")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Memory fact confidence must be between 0 and 1.")
        now = time.time()
        observed_at = now if observed_at is None else observed_at
        if not isinstance(observed_at, (int, float)) or not math.isfinite(observed_at):
            raise ValueError("Memory fact observed_at must be a finite Unix timestamp.")
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone() is None:
                conn.execute("ROLLBACK")
                raise SessionNotFoundError(session_id)
            # Match on casefolded subject+predicate and same entity (if present)
            entity_clause = "AND (entity IS NULL OR entity = ?)" if entity is None else "AND entity = ?"
            entity_param = entity if entity is not None else ""
            actives = conn.execute(
                f"SELECT * FROM memory_facts WHERE session_id=? AND subject=? AND predicate=? "
                f"{entity_clause} AND status='active' ORDER BY id",
                (session_id, subject, predicate, entity_param),
            ).fetchall()
            same = next((row for row in actives if row["value"] == value), None)
            if operation == "assert" and same is not None:
                conn.execute("COMMIT")
                return self._memory_row(same)
            if operation == "update" and len(actives) == 1 and same is not None:
                conn.execute("COMMIT")
                return self._memory_row(same)
            # Determine supersedes: link only for single-valued slots or explicit updates
            supersedes_id = None
            link_source = None
            if actives:
                if operation == "update":
                    # Explicit update: always link
                    supersedes_id = int(actives[-1]["id"])
                    link_source = "upsert_update"
                elif _is_single_valued_slot(predicate, value_kind, entity, actives[-1]["entity"], qualifier, actives[-1]["qualifier"]):
                    # Assert on single-valued slot: link to update the slot
                    supersedes_id = int(actives[-1]["id"])
                    link_source = "upsert_assert"
            # Append link provenance to source if linking
            final_source = f"{source};link_source={link_source}" if link_source else source
            cursor = conn.execute(
                "INSERT INTO memory_facts(session_id,subject,predicate,value,observed_at,source,confidence,status,superseded_by,created_at,evidence,observed_on,source_role,entity,qualifier,value_kind,supersedes) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (session_id, subject, predicate, value, observed_at, final_source, confidence, "active", None, now, evidence, observed_on, source_role, entity, qualifier, value_kind, supersedes_id),
            )
            fact_id = int(cursor.lastrowid)
            replaced = [int(row["id"]) for row in actives] if operation == "update" else []
            for old_id in replaced:
                conn.execute("UPDATE memory_facts SET status='superseded', superseded_by=? WHERE id=?", (fact_id, old_id))
            payload = json.dumps({"fact_id": fact_id, "subject": subject, "predicate": predicate, "replaces": replaced[0] if len(replaced) == 1 else replaced or None})
            conn.execute(
                "INSERT INTO events(session_id,version,kind,payload_json,created_at) VALUES(?,?,?,?,?)",
                (session_id, None, "memory_fact_recorded", payload, now),
            )
            row = conn.execute("SELECT * FROM memory_facts WHERE id=?", (fact_id,)).fetchone()
            conn.execute("COMMIT")
        return self._memory_row(row)

    def memory_facts(self, session_id: str, *, include_superseded: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM memory_facts WHERE session_id=?"
        if not include_superseded:
            query += " AND status='active'"
        query += " ORDER BY observed_at DESC, id DESC"
        with closing(self._connect()) as conn:
            rows = conn.execute(query, (session_id,)).fetchall()
        return [self._memory_row(row) for row in rows]

    @staticmethod
    def _memory_row(row: sqlite3.Row) -> dict[str, Any]:
        result = {
            "id": int(row["id"]), "session_id": row["session_id"], "subject": row["subject"],
            "predicate": row["predicate"], "value": row["value"], "observed_at": float(row["observed_at"]),
            "source": row["source"], "confidence": float(row["confidence"]), "status": row["status"],
            "superseded_by": row["superseded_by"], "created_at": float(row["created_at"]),
            "evidence": row["evidence"] if "evidence" in row.keys() else "",
            "observed_on": row["observed_on"] if "observed_on" in row.keys() else "",
            "source_role": row["source_role"] if "source_role" in row.keys() else "user",
        }
        if "entity" in row.keys() and row["entity"] is not None:
            result["entity"] = row["entity"]
        if "qualifier" in row.keys() and row["qualifier"] is not None:
            result["qualifier"] = row["qualifier"]
        if "value_kind" in row.keys() and row["value_kind"] is not None:
            result["value_kind"] = row["value_kind"]
        if "supersedes" in row.keys() and row["supersedes"] is not None:
            result["supersedes"] = int(row["supersedes"])
        return result

    def check_watermark(self, session_id: str, source_session_id: str, chunk_index: int, content_hash: str) -> bool:
        """Check if a chunk has already been ingested with this content hash."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT content_hash FROM ingestion_watermarks WHERE session_id=? AND source_session_id=? AND chunk_index=?",
                (session_id, source_session_id, chunk_index),
            ).fetchone()
        return row is not None and row["content_hash"] == content_hash

    def set_watermark(self, session_id: str, source_session_id: str, chunk_index: int, content_hash: str) -> None:
        """Record that a chunk has been ingested."""
        now = time.time()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT OR REPLACE INTO ingestion_watermarks (session_id, source_session_id, chunk_index, content_hash, ingested_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, source_session_id, chunk_index, content_hash, now),
            )
            conn.execute("COMMIT")

    def list_watermarks(self, session_id: str) -> list[dict[str, Any]]:
        """List all ingestion watermarks for a session."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT source_session_id, chunk_index, content_hash, ingested_at FROM ingestion_watermarks WHERE session_id=? ORDER BY source_session_id, chunk_index",
                (session_id,),
            ).fetchall()
        return [{"source_session_id": row["source_session_id"], "chunk_index": int(row["chunk_index"]), "content_hash": row["content_hash"], "ingested_at": float(row["ingested_at"])} for row in rows]

    @staticmethod
    def _validate_state(state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise TypeError("Session state must be a JSON object.")
        json.dumps(state)

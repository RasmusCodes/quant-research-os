"""SQLite connection handling, schema migrations, counters and the hash-chained audit log."""

from __future__ import annotations

import contextlib
import sqlite3
from importlib import resources
from pathlib import Path
from typing import Any, Iterator

from qros.util.hashing import canonical_json, sha256_text

SCHEMA_VERSION = 3
GENESIS_HASH = "0" * 64

# Upgrades from version N-1 to N, applied in order to registries created by an older qros. A new
# registry gets schema.sql directly, which always describes the latest version.
MIGRATIONS: dict[int, list[str]] = {
    2: [
        "ALTER TABLE hypotheses ADD COLUMN claimed_registered_at TEXT",
        "ALTER TABLE hypotheses ADD COLUMN claim_json TEXT",
        """CREATE TABLE sync_sources (
            source_key    TEXT PRIMARY KEY,
            connection    TEXT NOT NULL,
            project       TEXT,
            adapter       TEXT NOT NULL,
            run_key       TEXT NOT NULL,
            content_hash  TEXT NOT NULL,
            experiment_id TEXT REFERENCES experiments(id),
            status        TEXT NOT NULL,
            first_seen    TEXT NOT NULL,
            last_seen     TEXT NOT NULL,
            last_changed  TEXT NOT NULL,
            versions      INTEGER NOT NULL DEFAULT 1,
            error         TEXT)""",
        "CREATE INDEX idx_sync_sources_connection ON sync_sources(connection)",
        """CREATE TABLE sync_runs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            connection  TEXT NOT NULL,
            project     TEXT,
            adapter     TEXT NOT NULL,
            root        TEXT,
            started_at  TEXT NOT NULL,
            finished_at TEXT,
            discovered  INTEGER NOT NULL DEFAULT 0,
            added       INTEGER NOT NULL DEFAULT 0,
            changed     INTEGER NOT NULL DEFAULT 0,
            unchanged   INTEGER NOT NULL DEFAULT 0,
            missing     INTEGER NOT NULL DEFAULT 0,
            failed      INTEGER NOT NULL DEFAULT 0,
            error       TEXT)""",
    ],
    # Indexes for per-experiment lookups (an experiment's validations, notes and events), which read the
    # whole table without them: exporting a 4,000-experiment registry spent most of its time there.
    3: [
        "CREATE INDEX IF NOT EXISTS ix_notes_experiment ON notes(experiment_id)",
        "CREATE INDEX IF NOT EXISTS ix_notes_hypothesis ON notes(hypothesis_id)",
        "CREATE INDEX IF NOT EXISTS ix_validations_experiment ON validations(experiment_id)",
        "CREATE INDEX IF NOT EXISTS ix_reproductions_experiment ON reproductions(experiment_id)",
        "CREATE INDEX IF NOT EXISTS ix_events_entity ON events(entity_id)",
    ],
}


def connect(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=60.0, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 60000")
    try:
        conn.execute("PRAGMA journal_mode = WAL")
    except sqlite3.OperationalError:  # pragma: no cover - e.g. network drives
        pass
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def schema_sql() -> str:
    return resources.files("qros.registry").joinpath("schema.sql").read_text(encoding="utf-8")


def _run_script(conn: sqlite3.Connection, script: str) -> None:
    try:
        conn.executescript(script)
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def schema_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def migrate(conn: sqlite3.Connection, applied: list[int] | None = None) -> int:
    """Create or upgrade the schema. Returns the schema version after migrating.

    Each upgrade step runs in its own transaction together with its version bump, so an interrupted
    upgrade leaves the registry at the last complete version and the next open resumes from there.
    Steps this call applied are appended to ``applied``.
    """
    version = schema_version(conn)
    if version > SCHEMA_VERSION:
        raise RuntimeError(
            f"Registry schema v{version} is newer than this qros (v{SCHEMA_VERSION}); upgrade quant-research-os."
        )
    if version == 0:
        _run_script(conn, "BEGIN;\n" + schema_sql() + f"\nPRAGMA user_version = {SCHEMA_VERSION};\nCOMMIT;")
        return SCHEMA_VERSION
    while version < SCHEMA_VERSION:
        conn.execute("BEGIN IMMEDIATE")
        try:
            version = schema_version(conn)  # another process may have upgraded while this one waited
            if version < SCHEMA_VERSION:
                step = version + 1
                for statement in MIGRATIONS[step]:
                    conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {step}")
                version = step
                if applied is not None:
                    applied.append(step)
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    return version


@contextlib.contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """BEGIN IMMEDIATE ... COMMIT, re-entrant via savepoints."""
    if conn.in_transaction:
        name = f"sp_{id(object())}"
        conn.execute(f"SAVEPOINT {name}")
        try:
            yield conn
        except BaseException:
            conn.execute(f"ROLLBACK TO {name}")
            conn.execute(f"RELEASE {name}")
            raise
        conn.execute(f"RELEASE {name}")
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def next_counter(conn: sqlite3.Connection, name: str) -> int:
    row = conn.execute("SELECT value FROM counters WHERE name = ?", (name,)).fetchone()
    value = (row[0] if row else 0) + 1
    conn.execute(
        "INSERT INTO counters(name, value) VALUES(?, ?) ON CONFLICT(name) DO UPDATE SET value = excluded.value",
        (name, value),
    )
    return value


def get_meta(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


# --------------------------------------------------------------------------- audit log


def event_hash(prev_hash: str, seq: int, at: str, actor: str | None, action: str, entity: str,
               entity_id: str | None, payload_json: str) -> str:
    body = canonical_json({
        "seq": seq, "at": at, "actor": actor, "action": action, "entity": entity,
        "entity_id": entity_id, "payload": payload_json,
    })
    return sha256_text(prev_hash + "|" + body)


def append_event(conn: sqlite3.Connection, at: str, actor: str | None, action: str, entity: str,
                 entity_id: str | None, payload: Any) -> str:
    row = conn.execute("SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
    seq, prev = (row[0] + 1, row[1]) if row else (1, GENESIS_HASH)
    payload_json = canonical_json(payload if payload is not None else {})
    digest = event_hash(prev, seq, at, actor, action, entity, entity_id, payload_json)
    conn.execute(
        "INSERT INTO events(seq, at, actor, action, entity, entity_id, payload_json, prev_hash, hash)"
        " VALUES(?,?,?,?,?,?,?,?,?)",
        (seq, at, actor, action, entity, entity_id, payload_json, prev, digest),
    )
    return digest


def verify_events(conn: sqlite3.Connection) -> dict[str, Any]:
    """Recompute the hash chain. Any edited, inserted or removed event breaks it."""
    prev, count, first_bad = GENESIS_HASH, 0, None
    expected_seq = 1
    for row in conn.execute("SELECT * FROM events ORDER BY seq"):
        count += 1
        ok = (
            row["seq"] == expected_seq
            and row["prev_hash"] == prev
            and row["hash"] == event_hash(prev, row["seq"], row["at"], row["actor"], row["action"],
                                          row["entity"], row["entity_id"], row["payload_json"])
        )
        if not ok and first_bad is None:
            first_bad = row["seq"]
        prev = row["hash"]
        expected_seq = row["seq"] + 1
    return {"ok": first_bad is None, "events": count, "head": prev, "first_bad_seq": first_bad}

"""Memory layer (L5): per-session memory stored in SQLite so it survives restarts.

Stores the conversation turns, the symptoms the user reported, the fixes they
already tried, and the results of system checks already run. get_context()
(added in a later step) turns this into a short summary for the LLM prompt.
"""

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

# project-root/data/p07.db, built from this file's location so it does not depend
# on the folder the program is started from. *.db files are git-ignored.
# Tests point DB_PATH at a temporary file instead.
DB_PATH = Path(__file__).parent.parent / "data" / "p07.db"

# CREATE TABLE IF NOT EXISTS is safe to run on every connection: existing tables
# and their data are left alone. Timestamps are ISO-8601 text in UTC because
# SQLite has no date type, and ISO strings sort in time order.
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(id),
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

-- UNIQUE stops the same symptom or fix being stored twice in one session
-- (exact text only).
CREATE TABLE IF NOT EXISTS symptoms (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(id),
    description TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    UNIQUE (session_id, description)
);

CREATE TABLE IF NOT EXISTS attempted_fixes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(id),
    description TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    UNIQUE (session_id, description)
);

-- Successful system checks, so the agent remembers the device and what it
-- already found. target_id is a device or printer ID; findings is a JSON list.
CREATE TABLE IF NOT EXISTS checks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(id),
    tool_name   TEXT NOT NULL,
    target_id   TEXT NOT NULL,
    findings    TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
"""


def _connect() -> sqlite3.Connection:
    """Opens the database, creating the folder and tables if they do not exist yet."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    # SQLite ignores REFERENCES unless foreign keys are switched on, per connection.
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _now() -> str:
    """Current time in UTC as ISO text, e.g. '2026-12-10T14:05:31+00:00'."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write(sql: str, params: tuple) -> None:
    """Runs one INSERT on a fresh connection, commits it, and always closes."""
    conn = _connect()
    try:
        # 'with conn' commits on success and rolls back on error, but does NOT close.
        with conn:
            conn.execute(sql, params)
    finally:
        conn.close()


def _clean_text(text, what: str) -> str:
    """Trims and collapses repeated spaces; rejects missing or blank text."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{what} must be non-empty text.")
    return " ".join(text.split())


# Table names cannot be '?' placeholders in SQL, so they are checked against
# this allow-list instead. Only our own code passes them, never user text.
FACT_TABLES = {"symptoms", "attempted_fixes"}


def _add_fact(table: str, session_id: str, text, what: str) -> None:
    if table not in FACT_TABLES:
        raise ValueError(f"Unknown memory table '{table}'.")
    description = _clean_text(text, what)
    # INSERT OR IGNORE: if UNIQUE (session_id, description) already exists, skip quietly.
    _write(f"INSERT OR IGNORE INTO {table} (session_id, description, created_at) VALUES (?, ?, ?)",
           (session_id, description, _now()))


# ---------------------------------------------------------------------------
# Public write functions
# ---------------------------------------------------------------------------
# Values always go through '?' placeholders, never into the SQL text, so user
# input such as "'); DROP TABLE symptoms; --" is stored as plain text.
# Writing to a session that does not exist raises sqlite3.IntegrityError
# (foreign key): that is a bug in the caller and should fail loudly.

def create_session() -> str:
    """Creates a new session and returns its ID, e.g. 'S-3F9A1C2B'."""
    session_id = "S-" + uuid.uuid4().hex[:8].upper()
    _write("INSERT INTO sessions (id, created_at) VALUES (?, ?)", (session_id, _now()))
    return session_id


def session_exists(session_id: str) -> bool:
    """True if this session ID is stored (used to resume a session)."""
    conn = _connect()
    try:
        row = conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone()
    finally:
        conn.close()
    return row is not None


def save_turn(session_id: str, role: str, content: str) -> None:
    """Stores one chat message. role must be 'user' or 'assistant'."""
    if role not in ("user", "assistant"):
        raise ValueError(f"role must be 'user' or 'assistant', not '{role}'.")
    _write("INSERT INTO turns (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
           (session_id, role, content, _now()))


def add_symptom(session_id: str, symptom: str) -> None:
    """Remembers a symptom for this session (duplicates are ignored)."""
    _add_fact("symptoms", session_id, symptom, "symptom")


def add_attempted_fix(session_id: str, fix: str) -> None:
    """Remembers a fix the user already tried (duplicates are ignored)."""
    _add_fact("attempted_fixes", session_id, fix, "fix")


def save_check(session_id: str, tool_name: str, target_id: str, findings: list[str]) -> None:
    """Remembers a successful system check: which tool, on which device/printer, what it found."""
    # SQLite has no list type, so findings are stored as JSON text.
    _write("INSERT INTO checks (session_id, tool_name, target_id, findings, created_at) "
           "VALUES (?, ?, ?, ?, ?)",
           (session_id, tool_name, target_id, json.dumps(findings), _now()))


# ---------------------------------------------------------------------------
# Public read functions
# ---------------------------------------------------------------------------

def _fetch_all(conn: sqlite3.Connection, sql: str, params: tuple) -> list[tuple]:
    return conn.execute(sql, params).fetchall()


def get_context(session_id: str) -> str:
    """Builds the memory summary injected into every LLM prompt.

    Every section is always shown ("none recorded yet" when empty), so the LLM
    can tell "nothing happened" apart from "memory is missing".
    """
    if not session_exists(session_id):
        raise ValueError(f"Unknown session '{session_id}'.")

    conn = _connect()
    try:
        symptoms = _fetch_all(conn, "SELECT description FROM symptoms WHERE session_id = ? ORDER BY id",
                              (session_id,))
        fixes = _fetch_all(conn, "SELECT description FROM attempted_fixes WHERE session_id = ? ORDER BY id",
                           (session_id,))
        checks = _fetch_all(conn, "SELECT tool_name, target_id, findings FROM checks "
                                  "WHERE session_id = ? ORDER BY id", (session_id,))
    finally:
        conn.close()

    # Devices/printers come from the checks table, in the order they were first checked.
    targets = []
    for _tool_name, target_id, _findings in checks:
        if target_id not in targets:
            targets.append(target_id)

    lines = [f"Session memory ({session_id}):"]
    lines.append("Devices/printers checked: " + (", ".join(targets) if targets else "none recorded yet"))

    lines.append("Symptoms reported:")
    lines.extend(_bullets([row[0] for row in symptoms]))

    # The rule sits right next to the data, so the LLM sees it every turn (FR6).
    lines.append("Fixes the user already tried (do not suggest these again):")
    lines.extend(_bullets([row[0] for row in fixes]))

    lines.append("Checks already run:")
    check_lines = []
    for tool_name, target_id, findings_json in checks:
        findings = json.loads(findings_json)
        summary = "; ".join(findings) if findings else "no problems found"
        check_lines.append(f"{tool_name} on {target_id}: {summary}")
    lines.extend(_bullets(check_lines))

    return "\n".join(lines)


def _bullets(items: list[str]) -> list[str]:
    """Formats items as '- item' lines, or one 'none recorded yet' line if empty."""
    if not items:
        return ["- none recorded yet"]
    return [f"- {item}" for item in items]


def get_recent_turns(session_id: str, limit: int = 6) -> list[dict]:
    """Returns the last `limit` turns, oldest first, in OpenAI message format:
    [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    """
    conn = _connect()
    try:
        # DESC + LIMIT picks the newest turns; they are reversed below into reading order.
        rows = _fetch_all(conn, "SELECT role, content FROM turns WHERE session_id = ? "
                                "ORDER BY id DESC LIMIT ?", (session_id, limit))
    finally:
        conn.close()
    return [{"role": role, "content": content} for role, content in reversed(rows)]

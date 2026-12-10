"""Unit tests for the memory layer (L5).

Run from the project root:  python -m pytest tests/test_memory.py -v
Every test gets its own empty temporary database, so the real data/p07.db is never touched.
"""
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from src import memory

PROJECT_ROOT = Path(__file__).parent.parent


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    # tmp_path is a new empty folder per test; monkeypatch restores DB_PATH afterwards.
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "test.db")


def count_rows(table: str, session_id: str) -> int:
    """Direct SQL count, for facts the summary text cannot show (e.g. 'stored once')."""
    conn = sqlite3.connect(memory.DB_PATH)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table} WHERE session_id = ?",
                            (session_id,)).fetchone()[0]
    finally:
        conn.close()


# --- A. Sessions ------------------------------------------------------------

def test_new_session_has_expected_id_format_and_exists():
    sid = memory.create_session()
    assert re.fullmatch(r"S-[0-9A-F]{8}", sid)
    assert memory.session_exists(sid) is True


def test_unknown_session_does_not_exist():
    memory.create_session()
    assert memory.session_exists("S-NOPE") is False


def test_two_sessions_get_different_ids():
    assert memory.create_session() != memory.create_session()


# --- B. Turns ---------------------------------------------------------------

def test_recent_turns_are_oldest_first():
    sid = memory.create_session()
    memory.save_turn(sid, "user", "first")
    memory.save_turn(sid, "assistant", "second")
    assert memory.get_recent_turns(sid) == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "second"},
    ]


def test_recent_turns_keeps_only_the_newest():
    sid = memory.create_session()
    for i in range(1, 9):
        memory.save_turn(sid, "user", f"message {i}")
    turns = memory.get_recent_turns(sid, limit=6)
    assert [t["content"] for t in turns] == [f"message {i}" for i in range(3, 9)]


def test_invalid_role_is_rejected():
    sid = memory.create_session()
    with pytest.raises(ValueError, match="role"):
        memory.save_turn(sid, "tool", "x")


# --- C. Symptoms (facts) ----------------------------------------------------

def test_duplicate_symptom_is_stored_once():
    sid = memory.create_session()
    memory.add_symptom(sid, "slow internet")
    memory.add_symptom(sid, "slow internet")
    assert count_rows("symptoms", sid) == 1


def test_symptom_whitespace_is_cleaned():
    sid = memory.create_session()
    memory.add_symptom(sid, "  slow    internet ")
    assert "- slow internet" in memory.get_context(sid)


@pytest.mark.parametrize("bad_value", ["", "   ", None])
def test_blank_symptom_is_rejected(bad_value):
    sid = memory.create_session()
    with pytest.raises(ValueError, match="non-empty"):
        memory.add_symptom(sid, bad_value)


# --- D. Attempted fixes (FR6, UC3) ------------------------------------------

def test_fix_is_listed_under_do_not_suggest_heading():
    sid = memory.create_session()
    memory.add_attempted_fix(sid, "restarted router")
    context = memory.get_context(sid)
    heading = "Fixes the user already tried (do not suggest these again):"
    # The fix must appear directly under the heading, not anywhere in the text.
    assert f"{heading}\n- restarted router" in context


# --- E. get_context content -------------------------------------------------

def test_new_session_context_says_none_recorded():
    sid = memory.create_session()
    context = memory.get_context(sid)
    assert "Devices/printers checked: none recorded yet" in context
    assert context.count("- none recorded yet") == 3


def test_full_session_context_contains_every_fact():
    sid = memory.create_session()
    memory.add_symptom(sid, "slow internet")
    memory.add_attempted_fix(sid, "restarted router")
    memory.save_check(sid, "check_network", "LAP-0388", ["Weak Wi-Fi signal: -78 dBm"])
    context = memory.get_context(sid)
    assert "Devices/printers checked: LAP-0388" in context
    assert "- slow internet" in context
    assert "- restarted router" in context
    assert "- check_network on LAP-0388: Weak Wi-Fi signal: -78 dBm" in context


def test_check_without_findings_says_no_problems_found():
    sid = memory.create_session()
    memory.save_check(sid, "check_disk_space", "DESK-0045", [])
    assert "- check_disk_space on DESK-0045: no problems found" in memory.get_context(sid)


def test_device_checked_twice_is_listed_once():
    sid = memory.create_session()
    memory.save_check(sid, "check_network", "LAP-0388", [])
    memory.save_check(sid, "check_disk_space", "LAP-0388", [])
    assert "Devices/printers checked: LAP-0388\n" in memory.get_context(sid)


# --- F. Sessions are isolated -----------------------------------------------

def test_one_sessions_facts_never_appear_in_another():
    session_a = memory.create_session()
    session_b = memory.create_session()
    memory.add_symptom(session_a, "printer jammed")
    memory.add_attempted_fix(session_a, "turned printer off and on")
    context_b = memory.get_context(session_b)
    assert "printer jammed" not in context_b
    assert "turned printer off and on" not in context_b


# --- G. Programming errors fail loudly --------------------------------------

def test_context_for_unknown_session_raises():
    with pytest.raises(ValueError, match="Unknown session"):
        memory.get_context("S-NOPE")


def test_writing_to_unknown_session_raises():
    memory.create_session()   # makes sure the tables exist
    with pytest.raises(sqlite3.IntegrityError):
        memory.add_symptom("S-NOPE", "slow internet")


# --- H. SQL injection is stored as plain text -------------------------------

def test_sql_injection_text_is_stored_as_plain_text():
    sid = memory.create_session()
    malicious = "'); DROP TABLE symptoms; --"
    memory.add_symptom(sid, malicious)
    assert f"- {malicious}" in memory.get_context(sid)
    assert count_rows("symptoms", sid) == 1   # the table still exists and holds the row


# --- I. Memory survives a real process restart (UC4) ------------------------

def test_memory_survives_a_process_restart():
    sid = memory.create_session()
    memory.add_symptom(sid, "slow internet")
    memory.add_attempted_fix(sid, "restarted router")
    memory.save_check(sid, "check_network", "LAP-0388", ["Weak Wi-Fi signal: -78 dBm"])

    # A brand-new Python process shares nothing in RAM with this test: the only
    # way it can know these facts is by reading the database file.
    code = ("import sys; from pathlib import Path; from src import memory; "
            "memory.DB_PATH = Path(sys.argv[1]); print(memory.get_context(sys.argv[2]))")
    completed = subprocess.run([sys.executable, "-c", code, str(memory.DB_PATH), sid],
                               capture_output=True, text=True, check=True, cwd=PROJECT_ROOT)

    output = completed.stdout
    assert "Devices/printers checked: LAP-0388" in output
    assert "- slow internet" in output
    assert "- restarted router" in output

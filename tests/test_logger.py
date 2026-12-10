"""Unit tests for the logger (display lines and transcripts).

Run from the project root:  python -m pytest tests/test_logger.py -v
Events are built from real tool output, so no LLM is needed.
"""
from src.logger import Transcript, format_event
from src.tools import run_tool


def event(name, args, outcome):
    return {"round": 1, "name": name, "args": args, "outcome": outcome}


# --- A. Event lines ------------------------------------------------------------

def test_symptom_event_line():
    lines = format_event(event("record_symptom", {"symptom": "slow internet"},
                               {"ok": True, "result": "Symptom recorded."}))
    assert lines == ['[MEMORY] symptom saved: "slow internet"']


def test_fix_event_line():
    lines = format_event(event("record_attempted_fix", {"fix": "restarted router"},
                               {"ok": True, "result": "Fix recorded."}))
    assert lines == ['[MEMORY] attempted fix saved: "restarted router"']


def test_successful_check_shows_tool_and_memory_lines():
    args = {"device_id": "LAP-0388"}
    lines = format_event(event("check_network", args, run_tool("check_network", args)))
    assert lines == [
        "[TOOL] check_network(LAP-0388) -> Weak Wi-Fi signal: -78 dBm; High latency: 320 ms; Packet loss: 3%",
        "[MEMORY] check result saved for LAP-0388",
    ]


def test_healthy_check_says_no_problems():
    args = {"device_id": "DESK-0045"}
    lines = format_event(event("check_disk_space", args, run_tool("check_disk_space", args)))
    assert lines[0] == "[TOOL] check_disk_space(DESK-0045) -> no problems found"


def test_failed_check_shows_error_and_no_memory_line():
    args = {"device_id": "LAP-9999"}
    lines = format_event(event("check_network", args, run_tool("check_network", args)))
    assert lines == ["[TOOL] check_network(LAP-9999) -> error: "
                     "Device LAP-9999 was not found in the asset register."]


def test_api_error_line():
    lines = format_event(event("llm_api_error", {},
                               {"ok": False, "error": "RateLimitError: quota exceeded"}))
    assert lines == ["[ERROR] LLM service: RateLimitError: quota exceeded"]


def test_long_api_error_is_shortened():
    lines = format_event(event("llm_api_error", {}, {"ok": False, "error": "RateLimitError: " + "x" * 500}))
    assert len(lines[0]) == len("[ERROR] LLM service: ") + 150 + 3 and lines[0].endswith("...")


# --- B. Transcript ---------------------------------------------------------------

def test_transcript_has_header_turns_and_event_lines(tmp_path):
    transcript = Transcript("S-TEST0001", "fake-model", resumed=True, folder=tmp_path)
    transcript.user("  LAP-0388   is slow ")
    transcript.agent("Your Wi-Fi is weak.", [event("record_symptom", {"symptom": "slow"},
                                                   {"ok": True, "result": "Symptom recorded."})])
    transcript.note("Session ended")

    text = transcript.path.read_text(encoding="utf-8")
    assert transcript.path.name.startswith("S-TEST0001_")
    assert "Session: S-TEST0001 (resumed)" in text and "Model:   fake-model" in text
    assert "YOU: LAP-0388 is slow" in text
    assert '  [MEMORY] symptom saved: "slow"\nAGENT: Your Wi-Fi is weak.' in text
    assert "Session ended" in text


def test_transcript_never_contains_a_rejected_secret(tmp_path):
    transcript = Transcript("S-TEST0002", "fake-model", resumed=False, folder=tmp_path)
    transcript.user("my password is Hunter2!")
    text = transcript.path.read_text(encoding="utf-8")
    assert "Hunter2" not in text
    assert "[message not stored: rejected by input check]" in text


def test_transcript_is_written_as_it_goes(tmp_path):
    # Readable before the conversation ends, so a crash still leaves evidence.
    transcript = Transcript("S-TEST0003", "fake-model", resumed=False, folder=tmp_path)
    transcript.user("Printer PRN-0102 is jammed")
    assert "YOU: Printer PRN-0102 is jammed" in transcript.path.read_text(encoding="utf-8")

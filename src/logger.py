"""Display lines and conversation transcripts (L3: presentation kept separate from logic).

The orchestrator prints nothing; it returns events. This module turns those events
into [TOOL] / [MEMORY] / [ERROR] lines and writes transcripts to evidence/transcripts/.
"""
from datetime import datetime
from pathlib import Path

from src.orchestrator import InputRejected, preprocess_input

TRANSCRIPT_DIR = Path(__file__).parent.parent / "evidence" / "transcripts"
MAX_ERROR_CHARS = 150      # provider errors can be very long; the start says what happened

# Memory function -> (argument name, label shown to the user)
MEMORY_LABELS = {
    "record_symptom": ("symptom", "symptom saved"),
    "record_attempted_fix": ("fix", "attempted fix saved"),
}


# ---------------------------------------------------------------------------
# Event lines
# ---------------------------------------------------------------------------

def format_event(event: dict) -> list[str]:
    """Turns one event from handle_turn into one or more display lines."""
    name = event["name"]
    outcome = event["outcome"]

    if name == "llm_api_error":
        error = outcome["error"]
        if len(error) > MAX_ERROR_CHARS:
            error = error[:MAX_ERROR_CHARS] + "..."
        return [f"[ERROR] LLM service: {error}"]

    if name in MEMORY_LABELS:
        arg_name, label = MEMORY_LABELS[name]
        if outcome["ok"]:
            return [f'[MEMORY] {label}: "{event["args"].get(arg_name)}"']
        return [f"[MEMORY] {name} failed: {outcome['error']}"]

    return _format_check(name, event["args"], outcome)


def _format_check(name: str, args: dict, outcome: dict) -> list[str]:
    arguments = ", ".join(str(value) for value in args.values())
    if not outcome["ok"]:
        return [f"[TOOL] {name}({arguments}) -> error: {outcome['error']}"]

    result = outcome["result"]
    findings = "; ".join(result["findings"]) or "no problems found"
    target_id = result.get("device_id") or result.get("printer_id")
    # Two lines because the code did two things: ran the tool (L4) and saved its result (L5).
    return [f"[TOOL] {name}({arguments}) -> {findings}",
            f"[MEMORY] check result saved for {target_id}"]


# ---------------------------------------------------------------------------
# Transcript file
# ---------------------------------------------------------------------------

class Transcript:
    """Writes one conversation to evidence/transcripts/<session>_<date-time>.txt."""

    def __init__(self, session_id: str, model: str, resumed: bool, folder: Path = TRANSCRIPT_DIR):
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = folder / f"{session_id}_{stamp}.txt"
        self._write(f"Session: {session_id} ({'resumed' if resumed else 'new'})")
        self._write(f"Model:   {model}")
        self._write(f"Started: {datetime.now().isoformat(timespec='seconds')}")
        self._write("-" * 60)

    def _write(self, line: str) -> None:
        # Append and close on every line, so a crash or Ctrl+C keeps everything so far.
        with open(self.path, "a", encoding="utf-8") as file:
            file.write(line + "\n")

    def user(self, text: str) -> None:
        # Same check as the orchestrator: a rejected message (e.g. a password)
        # must never end up in an evidence file that is committed to git.
        try:
            shown = preprocess_input(text)
        except InputRejected:
            shown = "[message not stored: rejected by input check]"
        self._write(f"\nYOU: {shown}")

    def agent(self, reply: str, events: list[dict]) -> None:
        for event in events:
            for line in format_event(event):
                self._write(f"  {line}")
        self._write(f"AGENT: {reply}")

    def note(self, text: str) -> None:
        self._write(f"\n[{datetime.now().isoformat(timespec='seconds')}] {text}")

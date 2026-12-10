"""Command-line chat for the IT troubleshooting agent.

Start a new session:     python -m src.main
Resume a session:        python -m src.main --session S-1A2B3C4D
Type 'quit' (or press Ctrl+C) to end; the session stays in data/p07.db.
"""
import argparse
import sys

from src import memory
from src.logger import Transcript, format_event
from src.orchestrator import ConfigError, handle_turn, load_config, make_client

EXIT_WORDS = {"quit", "exit", "bye"}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IT troubleshooting dialogue agent (CLI).")
    parser.add_argument("--session", help="resume an existing session, e.g. S-1A2B3C4D")
    return parser.parse_args(argv)


def start_session(requested_id):
    """Returns (session_id, resumed), or (None, False) if the requested ID is unknown."""
    if requested_id is None:
        return memory.create_session(), False
    session_id = requested_id.strip().upper()
    if not memory.session_exists(session_id):
        return None, False
    return session_id, True


def chat_loop(session_id: str, client, model: str, transcript: Transcript) -> None:
    """Reads user messages until an exit word, end of input or Ctrl+C."""
    while True:
        try:
            text = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text.strip().lower() in EXIT_WORDS:
            return

        transcript.user(text)
        try:
            reply, events = handle_turn(session_id, text, client, model)
        except KeyboardInterrupt:
            print("\n(interrupted)")
            return

        for event in events:
            for line in format_event(event):
                print(f"  {line}")
        print(f"\nAgent: {reply}")
        transcript.agent(reply, events)


def main(argv=None) -> int:
    # LLM replies can contain characters (e.g. "…", emoji) that the default
    # Windows console encoding cannot print; replace them instead of crashing.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)

    try:
        config = load_config()
    except ConfigError as error:
        print(f"Configuration problem: {error}")
        return 1

    session_id, resumed = start_session(args.session)
    if session_id is None:
        print(f"Session {args.session} was not found. Start a new one with: python -m src.main")
        return 1

    client = make_client(config)
    transcript = Transcript(session_id, config["model"], resumed)
    print(f"IT Support Assistant - session {session_id} ({'resumed' if resumed else 'new'})")
    if resumed:
        print(memory.get_context(session_id))
    print("Describe your IT problem. Type 'quit' to end.")

    chat_loop(session_id, client, config["model"], transcript)

    transcript.note("Session ended")
    print(f"Session saved. Resume with: python -m src.main --session {session_id}")
    print(f"Transcript: {transcript.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

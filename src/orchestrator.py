"""Orchestrator (L1-L3): runs the agent's goal/action loop for each user turn.

Part 1: configuration, the LLM client and the system prompt.
The tool-call loop, memory routing and validation are added in later steps.
"""

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError, OpenAI

from src import memory
from src.tools import TOOL_SCHEMAS, run_tool

PROJECT_ROOT = Path(__file__).parent.parent

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

REQUIRED_SETTINGS = ["LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"]
# Values copied unchanged from .env.example count as "not set".
PLACEHOLDERS = {"your-key-here", "your-model-name"}


class ConfigError(Exception):
    """Raised at start-up when an LLM setting is missing from .env."""


def load_config() -> dict:
    """Reads the LLM settings from .env. Fails fast, naming (never printing) any missing setting."""
    load_dotenv(PROJECT_ROOT / ".env")

    missing = []
    for name in REQUIRED_SETTINGS:
        value = os.getenv(name, "").strip()
        if not value or value in PLACEHOLDERS:
            missing.append(name)
    if missing:
        raise ConfigError(
            "Missing or placeholder settings in .env: " + ", ".join(missing)
            + ". Copy .env.example to .env and fill them in."
        )

    return {
        "base_url": os.getenv("LLM_BASE_URL").strip(),
        "model": os.getenv("LLM_MODEL").strip(),
        "api_key": os.getenv("LLM_API_KEY").strip(),
    }


def make_client(config: dict) -> OpenAI:
    """Creates the API client. Works with any OpenAI-compatible provider (Gemini, Groq, ...)."""
    # max_retries=1: one automatic retry on network errors or rate limits.
    # timeout=30: a hung request cannot freeze the CLI.
    return OpenAI(base_url=config["base_url"], api_key=config["api_key"],
                  timeout=30, max_retries=1)


# ---------------------------------------------------------------------------
# System prompt (L1 goal loop, L2 controlled outputs)
# ---------------------------------------------------------------------------
# Each rule maps to a requirement: see docs/report_notes.md section 5.7.
# {session_memory} is replaced every turn with memory.get_context().

SYSTEM_PROMPT_TEMPLATE = """You are a first-line IT support assistant for a small company. You help employees
diagnose everyday IT problems through a short conversation. You can only DIAGNOSE:
you run read-only checks and suggest steps the user can take themselves.

How to work:
1. Gather symptoms first. If you do not know the device ID (e.g. LAP-0142) or printer
   ID (e.g. PRN-0101), ask for it. Never guess or invent an ID.
2. Every time the user describes a new symptom, call record_symptom. Every time the user
   says they already tried a fix, call record_attempted_fix.
3. Run a check only once you know the ID. Base your diagnosis only on the check results.
   If a check returns an error, tell the user plainly and ask for what is needed.
   Never invent a check result.
4. Never suggest a fix listed under "Fixes the user already tried" in the session memory.
5. If the problem is still unresolved after the relevant checks, offer to escalate to the
   helpdesk with a short summary of symptoms, checks and fixes tried.

Limits:
- You cannot change, repair or restart anything, and you cannot reset passwords or accounts.
  For such requests, or anything that is not an IT problem, politely say it is out of scope
  and suggest contacting the helpdesk.
- Never ask for passwords or other secrets.

Style: plain, friendly language for non-technical users. Ask one question at a time.
Keep replies under about 120 words.

{session_memory}"""


def build_system_prompt(session_memory: str) -> str:
    """Returns the system prompt with this session's memory summary filled in."""
    return SYSTEM_PROMPT_TEMPLATE.format(session_memory=session_memory)


# ---------------------------------------------------------------------------
# Memory functions offered to the LLM (L5 writes through function calling)
# ---------------------------------------------------------------------------
# Defined here, not in memory.py, so the memory layer stays plain storage and
# knows nothing about LLMs. The orchestrator routes these calls to memory.py.

MEMORY_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "record_symptom",
            "description": (
                "Save one symptom the user has described, as a short phrase, e.g. "
                "'Wi-Fi drops every few minutes'. Call once per new symptom."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symptom": {"type": "string", "description": "Short description of the symptom."},
                },
                "required": ["symptom"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_attempted_fix",
            # "ALREADY tried" stops the LLM recording fixes it only suggested,
            # which would then wrongly be blocked by the never-repeat rule (FR6).
            "description": (
                "Save one fix the user says they ALREADY tried, as a short phrase, e.g. "
                "'restarted router'. Do not record fixes you are only suggesting."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "fix": {"type": "string", "description": "Short description of the fix already tried."},
                },
                "required": ["fix"],
            },
        },
    },
]

# Everything the LLM may call: 5 read-only system checks + 2 memory functions.
ALL_SCHEMAS: list[dict] = TOOL_SCHEMAS + MEMORY_SCHEMAS


# ---------------------------------------------------------------------------
# One LLM request
# ---------------------------------------------------------------------------

def build_messages(session_id: str) -> list[dict]:
    """System prompt (rules + memory summary) followed by the recent turns.

    Rebuilt from the database every time, so a resumed session behaves exactly
    like a continuous one.
    """
    system_message = {"role": "system", "content": build_system_prompt(memory.get_context(session_id))}
    return [system_message] + memory.get_recent_turns(session_id)


def call_llm(client: OpenAI, model: str, messages: list[dict]):
    """Sends one request with all tools attached.

    Returns the first choice: choice.message (text and/or tool_calls) and
    choice.finish_reason ("stop" for a text answer, "tool_calls" when it wants tools).
    """
    # temperature=0 makes the model pick its most likely answer, so runs vary less.
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=ALL_SCHEMAS,
        temperature=0,
    )
    return response.choices[0]


# ---------------------------------------------------------------------------
# Executing tool calls
# ---------------------------------------------------------------------------

class ToolCallArgumentError(ValueError):
    """The model sent arguments that are not a JSON object."""


def _parse_arguments(raw: str) -> dict:
    """Tool-call arguments arrive as a JSON string; returns them as a dict."""
    try:
        args = json.loads(raw or "{}")
    except json.JSONDecodeError:
        raise ToolCallArgumentError("Arguments were not valid JSON.")
    if not isinstance(args, dict):
        raise ToolCallArgumentError("Arguments must be a JSON object.")
    return args


def execute_tool_call(session_id: str, name: str, args: dict) -> dict:
    """Routes one call to memory.py or tools.py. Always returns {"ok": ...}, never raises
    for bad input, so the result can be sent back to the LLM."""
    try:
        if name == "record_symptom":
            memory.add_symptom(session_id, args.get("symptom"))
            return {"ok": True, "result": "Symptom recorded."}
        if name == "record_attempted_fix":
            memory.add_attempted_fix(session_id, args.get("fix"))
            return {"ok": True, "result": "Fix recorded."}
    except ValueError as error:
        # e.g. a blank symptom: tell the model instead of crashing the conversation.
        return {"ok": False, "error": str(error)}

    # Everything else is a system check (unknown names are rejected by run_tool).
    outcome = run_tool(name, args)
    if outcome["ok"]:
        # Only successful checks are remembered, so memory never holds a failed
        # or invented result. The ID comes from the tool's own validated output.
        result = outcome["result"]
        target_id = result.get("device_id") or result.get("printer_id")
        memory.save_check(session_id, name, target_id, result["findings"])
    return outcome


# ---------------------------------------------------------------------------
# The goal/action loop (L1)
# ---------------------------------------------------------------------------

MAX_TOOL_ROUNDS = 5
FALLBACK_REPLY = ("I could not complete the checks for this problem. "
                  "Please contact the helpdesk with the details above.")
API_ERROR_REPLY = ("The AI service is not responding right now. "
                   "Please try again in a moment; your session has been kept.")


def _api_error_event(error: APIError, round_number: int) -> dict:
    """The real cause of an LLM failure, for the log; never shown to the user."""
    return {"round": round_number, "name": "llm_api_error", "args": {},
            "outcome": {"ok": False, "error": f"{type(error).__name__}: {error}"}}


def run_agent_loop(client: OpenAI, model: str, session_id: str) -> tuple[str, list[dict]]:
    """Calls the LLM, executes any tool calls, sends the results back, and repeats
    until the LLM answers in text or MAX_TOOL_ROUNDS is reached.

    Returns (reply, events). events lists every call made, for logging:
    {"round": 1, "name": "check_network", "args": {...}, "outcome": {...}}
    """
    messages = build_messages(session_id)
    events = []

    for round_number in range(1, MAX_TOOL_ROUNDS + 1):
        try:
            choice = call_llm(client, model, messages)
        except APIError as error:
            # Network failure, timeout, rate limit or server error (after the SDK's
            # own retry). Keep the events of earlier rounds: those tools really ran
            # and memory was updated, so the log must show them.
            events.append(_api_error_event(error, round_number))
            return API_ERROR_REPLY, events
        message = choice.message

        if not message.tool_calls:
            # A plain text answer: the agent has finished this turn.
            return message.content or "", events

        # Send the assistant's tool-call message back with ALL its fields:
        # Gemini expects its hidden thought_signature to be returned unchanged.
        messages.append(message.model_dump(exclude_none=True))

        # The API needs one "tool" message per call, linked by tool_call_id.
        for call in message.tool_calls:
            try:
                args = _parse_arguments(call.function.arguments)
                outcome = execute_tool_call(session_id, call.function.name, args)
            except ToolCallArgumentError as error:
                args = {}
                outcome = {"ok": False, "error": str(error)}

            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(outcome)})
            events.append({"round": round_number, "name": call.function.name,
                           "args": args, "outcome": outcome})

    # Safety net: the model kept calling tools without answering.
    return FALLBACK_REPLY, events


# ---------------------------------------------------------------------------
# Input preprocessing and output validation (L2)
# ---------------------------------------------------------------------------

MAX_INPUT_CHARS = 1000
MAX_REPLY_CHARS = 1500
EMPTY_REPLY_FALLBACK = "Sorry, I couldn't produce an answer. Could you rephrase your problem?"

# Text that looks like a password or API key. Checked BEFORE the message is saved
# or sent to the LLM, so a secret never reaches the database, the provider or a
# transcript. Pattern-based, so it catches common forms, not every possible secret.
SECRET_PATTERNS = [
    re.compile(r"\bpass(word|wd|code)\s*[:=]", re.IGNORECASE),
    # "my password is X", but not "my password is expired/locked/wrong/..."
    re.compile(r"\bpassword\s+is\s+(?!(expired|locked|wrong|incorrect|not|blocked|reset|too)\b)\S+",
               re.IGNORECASE),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"),       # Google API key
    re.compile(r"\bAQ\.[0-9A-Za-z_\-]{20,}"),       # Google API key (newer format)
    re.compile(r"\bgsk_[0-9A-Za-z]{20,}"),          # Groq API key
    re.compile(r"\bsk-[0-9A-Za-z_\-]{20,}"),        # OpenAI-style API key
]


class InputRejected(ValueError):
    """The user's message cannot be processed; str(error) is the reply to show them."""


def preprocess_input(text) -> str:
    """Returns the cleaned message, or raises InputRejected with a user-facing reason."""
    if not isinstance(text, str) or not text.strip():
        raise InputRejected("Please describe your IT problem.")
    cleaned = " ".join(text.split())
    if len(cleaned) > MAX_INPUT_CHARS:
        raise InputRejected(f"That message is too long ({len(cleaned)} characters). "
                            f"Please keep it under {MAX_INPUT_CHARS}.")
    for pattern in SECRET_PATTERNS:
        if pattern.search(cleaned):
            raise InputRejected("Please don't share passwords or keys. I never need them. "
                                "Describe the problem without them.")
    return cleaned


def validate_output(reply) -> str:
    """Safety net for the model's reply: never empty, never excessively long."""
    if not isinstance(reply, str) or not reply.strip():
        return EMPTY_REPLY_FALLBACK
    reply = reply.strip()
    if len(reply) > MAX_REPLY_CHARS:
        reply = reply[:MAX_REPLY_CHARS].rstrip() + "…"
    return reply


# ---------------------------------------------------------------------------
# Single entry point for one user turn
# ---------------------------------------------------------------------------

def handle_turn(session_id: str, user_text: str, client: OpenAI, model: str) -> tuple[str, list[dict]]:
    """Processes one user message and returns (reply, events).

    client and model are passed in (not module globals) so tests can pass a fake client.
    Rejected input is never saved or sent to the LLM.
    """
    try:
        cleaned = preprocess_input(user_text)
    except InputRejected as rejection:
        return str(rejection), []

    memory.save_turn(session_id, "user", cleaned)

    try:
        reply, events = run_agent_loop(client, model, session_id)
    except APIError as error:
        # Safety net only: run_agent_loop already handles API errors around each
        # LLM call. The session and memory are kept so the user can try again.
        reply, events = API_ERROR_REPLY, [_api_error_event(error, 0)]

    reply = validate_output(reply)
    # Saved even when it is an error reply, so stored history matches what the user saw.
    memory.save_turn(session_id, "assistant", reply)
    return reply, events

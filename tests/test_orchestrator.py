"""Unit tests for the orchestrator (L1-L3 plus routing to L4 tools and L5 memory).

Run from the project root:  python -m pytest tests/test_orchestrator.py -v
No real LLM is called: a FakeLLM returns scripted responses, so the tests are
offline, free, repeatable and independent of provider quotas.
"""
import copy
import json

import httpx
import openai
import pytest
from openai.types.chat import ChatCompletion

from src import memory
from src import orchestrator as orc


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "test.db")


# --- Fake LLM ------------------------------------------------------------------

class FakeLLM:
    """Stands in for the OpenAI client. Each create() call returns the next
    scripted response (or raises it, if it is an exception) and records the
    messages it was sent, so tests can inspect what the orchestrator sent."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        # Mimic the client.chat.completions.create(...) attribute chain.
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        # Deep copy: the orchestrator keeps appending to the same list afterwards.
        self.requests.append(copy.deepcopy(kwargs["messages"]))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _completion(message: dict, finish_reason: str) -> ChatCompletion:
    """Builds a real SDK response object, so model_dump() etc. behave as in production."""
    return ChatCompletion.model_validate({
        "id": "fake", "object": "chat.completion", "created": 0, "model": "fake-model",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
    })


def text_reply(text) -> ChatCompletion:
    return _completion({"role": "assistant", "content": text}, "stop")


def tool_reply(*calls) -> ChatCompletion:
    """calls: (name, arguments) pairs; arguments may be a dict or a raw string."""
    tool_calls = []
    for number, (name, arguments) in enumerate(calls, start=1):
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments)
        tool_calls.append({
            "id": f"call_{number}", "type": "function",
            "function": {"name": name, "arguments": arguments},
            # Like Gemini's hidden field, which must be sent back unchanged.
            "extra_content": {"google": {"thought_signature": f"sig_{number}"}},
        })
    return _completion({"role": "assistant", "content": None, "tool_calls": tool_calls}, "tool_calls")


def api_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=httpx.Request("POST", "http://fake-llm"))


def new_session_with(user_text: str) -> str:
    session_id = memory.create_session()
    memory.save_turn(session_id, "user", user_text)
    return session_id


def stored_turns(session_id: str) -> list[dict]:
    return memory.get_recent_turns(session_id, limit=100)


# --- A. Input preprocessing -------------------------------------------------------

@pytest.mark.parametrize("text", [
    "", "   ", None, "a" * 1001,
    "my password is Hunter2!", "password: abc123", "passcode=1234",
    "my key is AIzaSy" + "X" * 33,          # synthetic, not a real key
    "gsk_" + "a" * 30, "sk-" + "b" * 30,
])
def test_preprocess_rejects_empty_long_and_secrets(text):
    with pytest.raises(orc.InputRejected):
        orc.preprocess_input(text)


@pytest.mark.parametrize("text", [
    "My password is expired and Outlook won't open",
    "I forgot my password",
    "My password is not working",
])
def test_preprocess_allows_password_problems_without_a_secret(text):
    assert orc.preprocess_input(text) == text


def test_preprocess_trims_and_collapses_spaces():
    assert orc.preprocess_input("  printer   PRN-0102 \n jammed ") == "printer PRN-0102 jammed"


# --- B. Output validation ------------------------------------------------------

@pytest.mark.parametrize("reply", ["", "   ", None])
def test_empty_reply_becomes_fallback(reply):
    assert orc.validate_output(reply) == orc.EMPTY_REPLY_FALLBACK


def test_long_reply_is_trimmed():
    result = orc.validate_output("x" * 2000)
    assert len(result) == orc.MAX_REPLY_CHARS + 1 and result.endswith("…")


def test_normal_reply_is_unchanged():
    assert orc.validate_output("Please restart Outlook.") == "Please restart Outlook."


# --- C. Argument parsing --------------------------------------------------------

@pytest.mark.parametrize("raw", ["{not json", "[1, 2]", '"text"'])
def test_bad_arguments_raise(raw):
    with pytest.raises(orc.ToolCallArgumentError):
        orc._parse_arguments(raw)


def test_empty_arguments_become_empty_dict():
    assert orc._parse_arguments("") == {}


# --- D. Routing one tool call ----------------------------------------------------

def test_record_symptom_is_stored_in_memory():
    sid = memory.create_session()
    outcome = orc.execute_tool_call(sid, "record_symptom", {"symptom": "Wi-Fi drops"})
    assert outcome == {"ok": True, "result": "Symptom recorded."}
    assert "- Wi-Fi drops" in memory.get_context(sid)


def test_blank_fix_returns_error_instead_of_raising():
    sid = memory.create_session()
    outcome = orc.execute_tool_call(sid, "record_attempted_fix", {"fix": "  "})
    assert outcome["ok"] is False


def test_successful_check_is_saved_with_normalised_id():
    sid = memory.create_session()
    outcome = orc.execute_tool_call(sid, "check_network", {"device_id": " lap-0388 "})
    assert outcome["ok"] is True
    assert "check_network on LAP-0388: Weak Wi-Fi signal" in memory.get_context(sid)


@pytest.mark.parametrize("name, args", [
    ("check_network", {"device_id": "LAP-9999"}),      # unknown device
    ("format_disk", {"device_id": "LAP-0388"}),        # tool that does not exist
])
def test_failed_or_unknown_call_is_not_saved(name, args):
    sid = memory.create_session()
    assert orc.execute_tool_call(sid, name, args)["ok"] is False
    assert "Checks already run:\n- none recorded yet" in memory.get_context(sid)


# --- E. The tool-call loop ---------------------------------------------------------

def test_text_answer_needs_one_call_and_no_events():
    llm = FakeLLM([text_reply("Which device is it?")])
    reply, events = orc.run_agent_loop(llm, "fake-model", new_session_with("My PC is slow"))
    assert reply == "Which device is it?" and events == [] and len(llm.requests) == 1


def test_parallel_tool_calls_are_executed_and_answered():
    llm = FakeLLM([
        tool_reply(("record_symptom", {"symptom": "slow internet"}),
                   ("record_attempted_fix", {"fix": "restarted router"}),
                   ("check_network", {"device_id": "LAP-0388"})),
        text_reply("Your Wi-Fi signal is weak."),
    ])
    sid = new_session_with("LAP-0388 has slow internet, I restarted the router")
    reply, events = orc.run_agent_loop(llm, "fake-model", sid)

    assert reply == "Your Wi-Fi signal is weak."
    assert [e["name"] for e in events] == ["record_symptom", "record_attempted_fix", "check_network"]
    context = memory.get_context(sid)
    assert "- slow internet" in context and "- restarted router" in context
    assert "check_network on LAP-0388" in context


def test_second_request_carries_signature_and_one_tool_message_per_call():
    llm = FakeLLM([
        tool_reply(("record_symptom", {"symptom": "slow"}), ("check_network", {"device_id": "LAP-0388"})),
        text_reply("Done."),
    ])
    orc.run_agent_loop(llm, "fake-model", new_session_with("LAP-0388 slow"))

    second_request = llm.requests[1]
    assistant_message = second_request[-3]
    tool_messages = second_request[-2:]
    assert assistant_message["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "sig_1"}}
    assert [m["tool_call_id"] for m in tool_messages] == ["call_1", "call_2"]
    assert json.loads(tool_messages[1]["content"])["ok"] is True


def test_invalid_json_arguments_are_reported_to_the_model():
    llm = FakeLLM([tool_reply(("check_network", "{bad json")), text_reply("Sorry, let me retry.")])
    reply, events = orc.run_agent_loop(llm, "fake-model", new_session_with("LAP-0388 slow"))
    assert events[0]["outcome"] == {"ok": False, "error": "Arguments were not valid JSON."}
    assert reply == "Sorry, let me retry."


def test_loop_stops_after_max_rounds_with_fallback():
    endless = [tool_reply(("check_disk_space", {"device_id": "LAP-0277"}))
               for _ in range(orc.MAX_TOOL_ROUNDS + 2)]
    llm = FakeLLM(endless)
    reply, _ = orc.run_agent_loop(llm, "fake-model", new_session_with("LAP-0277 disk full"))
    assert reply == orc.FALLBACK_REPLY
    assert len(llm.requests) == orc.MAX_TOOL_ROUNDS


# --- F. handle_turn (the single entry point) ----------------------------------------

def test_rejected_input_is_not_saved_or_sent():
    llm = FakeLLM([])                      # any LLM call would fail: no responses scripted
    sid = memory.create_session()
    reply, _ = orc.handle_turn(sid, "my password is Hunter2!", llm, "fake-model")
    assert "don't share passwords" in reply
    assert llm.requests == [] and stored_turns(sid) == []


def test_normal_turn_saves_user_and_assistant_turns():
    llm = FakeLLM([text_reply("Which device is it?")])
    sid = memory.create_session()
    orc.handle_turn(sid, "  My PC   is slow ", llm, "fake-model")
    assert stored_turns(sid) == [{"role": "user", "content": "My PC is slow"},
                                 {"role": "assistant", "content": "Which device is it?"}]


def test_api_error_gives_friendly_reply_and_logs_cause():
    llm = FakeLLM([api_error()])
    sid = memory.create_session()
    reply, events = orc.handle_turn(sid, "LAP-0388 is slow", llm, "fake-model")
    assert reply == orc.API_ERROR_REPLY
    assert events[0]["name"] == "llm_api_error" and "APIConnectionError" in events[0]["outcome"]["error"]
    assert [t["role"] for t in stored_turns(sid)] == ["user", "assistant"]


def test_api_error_mid_turn_keeps_earlier_events():
    # Round 1 runs tools; round 2 fails. Found in a real run: the log lost round 1.
    llm = FakeLLM([
        tool_reply(("record_symptom", {"symptom": "slow internet"}),
                   ("check_network", {"device_id": "LAP-0388"})),
        api_error(),
    ])
    sid = memory.create_session()
    reply, events = orc.handle_turn(sid, "LAP-0388 has slow internet", llm, "fake-model")
    assert reply == orc.API_ERROR_REPLY
    assert [(e["round"], e["name"]) for e in events] == [
        (1, "record_symptom"), (1, "check_network"), (2, "llm_api_error")]
    assert "check_network on LAP-0388" in memory.get_context(sid)


def test_empty_model_reply_is_replaced_and_saved():
    llm = FakeLLM([text_reply("")])
    sid = memory.create_session()
    reply, _ = orc.handle_turn(sid, "LAP-0388 is slow", llm, "fake-model")
    assert reply == orc.EMPTY_REPLY_FALLBACK
    assert stored_turns(sid)[-1]["content"] == orc.EMPTY_REPLY_FALLBACK


# --- G. Context continuity across turns (UC4) ------------------------------------------

def test_next_turn_prompt_contains_memory_and_previous_turns():
    llm = FakeLLM([
        tool_reply(("record_attempted_fix", {"fix": "restarted router"})),
        text_reply("Which laptop is it?"),
        text_reply("Thanks, checking LAP-0388."),
    ])
    sid = memory.create_session()
    orc.handle_turn(sid, "Slow internet, I restarted the router", llm, "fake-model")
    orc.handle_turn(sid, "It is LAP-0388", llm, "fake-model")

    third_request = llm.requests[2]
    system_prompt = third_request[0]["content"]
    assert "- restarted router" in system_prompt.split("do not suggest these again")[1]
    assert [m["role"] for m in third_request[1:]] == ["user", "assistant", "user"]
    assert third_request[-1]["content"] == "It is LAP-0388"

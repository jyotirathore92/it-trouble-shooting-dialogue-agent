"""Unit tests for the tool layer (L4).

Run from the project root:  python -m pytest tests/test_tools.py -v
Most tests go through run_tool(), the same entry point the orchestrator uses.
"""
import json

import pytest

from src import tools
from src.tools import DEVICES, PRINTERS, TOOL_FUNCTIONS, TOOL_SCHEMAS, run_tool

DEVICE_TOOLS = ["check_network", "check_disk_space", "check_system_resources"]


# --- A. Schemas and functions match ----------------------------------------

def test_every_schema_has_a_function_and_vice_versa():
    schema_names = {schema["function"]["name"] for schema in TOOL_SCHEMAS}
    assert schema_names == set(TOOL_FUNCTIONS)


def test_schemas_serialise_to_json():
    # The SDK sends the schemas to the LLM provider as JSON.
    json.dumps(TOOL_SCHEMAS)


# --- B. Each designed fault is found ---------------------------------------

@pytest.mark.parametrize("tool, args, expected", [
    ("check_network", {"device_id": "LAP-0142"}, "DNS lookups are failing"),
    ("check_disk_space", {"device_id": "LAP-0277"}, "Disk almost full"),
    ("check_network", {"device_id": "LAP-0388"}, "Weak Wi-Fi signal"),
    ("check_service_status", {"device_id": "DESK-0031", "service": "outlook"}, "outlook service is stopped"),
    ("check_system_resources", {"device_id": "LAP-0419"}, "High CPU use"),
    ("check_system_resources", {"device_id": "LAP-0503"}, "restart is pending"),
    ("check_service_status", {"device_id": "LAP-0611", "service": "vpn"}, "vpn service is stopped"),
    ("check_network", {"device_id": "LAP-0724"}, "Weak Wi-Fi signal"),
    ("check_disk_space", {"device_id": "LAP-0724"}, "Disk almost full"),
    ("check_printer", {"printer_id": "PRN-0101"}, "offline"),
    ("check_printer", {"printer_id": "PRN-0102"}, "paper jam"),
])
def test_designed_fault_is_found(tool, args, expected):
    response = run_tool(tool, args)
    assert response["ok"] is True
    assert any(expected in finding for finding in response["result"]["findings"])


# --- C. Healthy records produce no findings --------------------------------

@pytest.mark.parametrize("tool", DEVICE_TOOLS)
def test_healthy_device_has_no_findings(tool):
    response = run_tool(tool, {"device_id": "DESK-0045"})
    assert response["ok"] is True
    assert response["result"]["findings"] == []


def test_healthy_printer_has_no_findings():
    response = run_tool("check_printer", {"printer_id": "PRN-0104"})
    assert response["result"]["findings"] == []


# --- D. Harmless formatting is normalised ----------------------------------

def test_device_id_and_service_are_normalised():
    response = run_tool("check_service_status", {"device_id": " lap-0142 ", "service": " Outlook "})
    assert response["ok"] is True
    assert response["result"]["device_id"] == "LAP-0142"
    assert response["result"]["service"] == "outlook"


# --- E. Invalid arguments are rejected with a clear error ------------------

@pytest.mark.parametrize("tool, args, expected_phrase", [
    ("check_network", {}, "Missing required argument"),
    ("check_network", {"device_id": 142}, "must be text"),
    ("check_network", {"device_id": "my-laptop!!"}, "not a valid device ID"),
    ("check_network", {"device_id": "LAP-0142xyz"}, "not a valid device ID"),
    ("check_network", {"device_id": "LAP-9999"}, "not found"),
    ("check_network", {"device_id": "PRN-0101"}, "not a valid device ID"),
    ("check_printer", {"printer_id": "LAP-0142"}, "not a valid printer ID"),
    ("check_printer", {"printer_id": "PRN-0999"}, "not found"),
    ("check_service_status", {"device_id": "LAP-0142", "service": "teams"}, "Unknown service"),
    ("check_service_status", {"device_id": "LAP-0142"}, "Missing required argument 'service'"),
])
def test_invalid_arguments_are_rejected(tool, args, expected_phrase):
    response = run_tool(tool, args)
    assert response["ok"] is False
    assert expected_phrase in response["error"]


# --- F. Errors never reveal valid IDs --------------------------------------

def test_not_found_error_does_not_list_real_ids():
    # If the LLM saw real IDs it might "diagnose" a device that isn't the user's.
    error = run_tool("check_network", {"device_id": "LAP-9999"})["error"]
    for real_id in list(DEVICES) + list(PRINTERS):
        assert real_id not in error


# --- G. run_tool never crashes ---------------------------------------------

def test_unknown_tool_is_rejected():
    response = run_tool("reboot_device", {"device_id": "LAP-0142"})
    assert response == {"ok": False, "error": "Unknown tool 'reboot_device'."}


def test_non_dict_arguments_are_rejected():
    response = run_tool("check_network", "LAP-0142")
    assert response["ok"] is False
    assert "JSON object" in response["error"]


def test_extra_arguments_are_ignored():
    response = run_tool("check_network", {"device_id": "LAP-0142", "verbose": True})
    assert response["ok"] is True


def test_bug_inside_a_tool_returns_generic_error(monkeypatch):
    def broken_tool(args):
        raise KeyError("simulated bug")

    # monkeypatch swaps the function for this test only and restores it afterwards.
    monkeypatch.setitem(tools.TOOL_FUNCTIONS, "check_network", broken_tool)
    response = run_tool("check_network", {"device_id": "LAP-0142"})
    assert response == {"ok": False, "error": "Tool 'check_network' failed unexpectedly."}


# --- H. Synthetic data is read-only ----------------------------------------

def test_changing_a_result_does_not_change_the_source_data():
    # If check_network returned the stored dict itself instead of a copy,
    # this change would leak into DEVICES.
    result = run_tool("check_network", {"device_id": "LAP-0142"})["result"]
    result["dns"] = "ok"
    assert DEVICES["LAP-0142"]["network"]["dns"] == "failing"


def test_changing_a_shared_section_does_not_affect_other_devices():
    # LAP-0142 and LAP-0277 share the same HEALTHY_SYSTEM dict object.
    result = run_tool("check_system_resources", {"device_id": "LAP-0142"})["result"]
    result["cpu_pct"] = 99
    assert DEVICES["LAP-0277"]["system"]["cpu_pct"] == 18

"""Tool layer (L4): validated, read-only mock system checks on synthetic devices.

The LLM never runs these functions itself. It reads TOOL_SCHEMAS, asks for a tool call,
and our code validates the request and runs the check (run_tool, added in a later step).
"""

import re

# ---------------------------------------------------------------------------
# Synthetic device data
# ---------------------------------------------------------------------------
# Made-up devices for a fictional company. Each one has a known fault so that
# demos and tests are predictable.
# Nothing here touches a real machine.

SERVICES = ["outlook", "vpn", "print_spooler", "onedrive"]

# Healthy values reused by most devices, so each entry only spells out what is different.
ALL_SERVICES_RUNNING = {"outlook": "running", "vpn": "running",
                        "print_spooler": "running", "onedrive": "running"}
HEALTHY_SYSTEM = {"cpu_pct": 18, "ram_pct": 45, "top_process": "explorer",
                  "uptime_days": 2, "pending_reboot": False}

DEVICES: dict[str, dict] = {
    # DNS failing: explains "can't reach Outlook" (UC2).
    "LAP-0142": {
        "network": {"connection": "wifi", "signal_dbm": -52, "dns": "failing",
                    "latency_ms": 840, "packet_loss_pct": 12},
        "disk": {"total_gb": 256, "free_gb": 110},
        "services": ALL_SERVICES_RUNNING,
        "system": HEALTHY_SYSTEM,
    },
    # Disk almost full: explains "my laptop is slow".
    "LAP-0277": {
        "network": {"connection": "wifi", "signal_dbm": -48, "dns": "ok",
                    "latency_ms": 35, "packet_loss_pct": 0},
        "disk": {"total_gb": 256, "free_gb": 8},
        "services": ALL_SERVICES_RUNNING,
        "system": HEALTHY_SYSTEM,
    },
    # Weak Wi-Fi signal: explains "my internet is slow" (UC1, UC3, UC4).
    "LAP-0388": {
        "network": {"connection": "wifi", "signal_dbm": -78, "dns": "ok",
                    "latency_ms": 320, "packet_loss_pct": 3},
        "disk": {"total_gb": 512, "free_gb": 240},
        "services": ALL_SERVICES_RUNNING,
        "system": HEALTHY_SYSTEM,
    },
    # Outlook service stopped: for the service-status check.
    "DESK-0031": {
        "network": {"connection": "ethernet", "signal_dbm": None, "dns": "ok",
                    "latency_ms": 12, "packet_loss_pct": 0},
        "disk": {"total_gb": 1024, "free_gb": 600},
        "services": {"outlook": "stopped", "vpn": "running",
                     "print_spooler": "running", "onedrive": "running"},
        "system": HEALTHY_SYSTEM,
    },
    # Fully healthy: checks that the agent reports "no problem found"
    # instead of inventing one.
    "DESK-0045": {
        "network": {"connection": "ethernet", "signal_dbm": None, "dns": "ok",
                    "latency_ms": 10, "packet_loss_pct": 0},
        "disk": {"total_gb": 512, "free_gb": 300},
        "services": ALL_SERVICES_RUNNING,
        "system": HEALTHY_SYSTEM,
    },
    # High CPU and RAM from a background process: "slow laptop" not caused by disk.
    "LAP-0419": {
        "network": {"connection": "wifi", "signal_dbm": -50, "dns": "ok",
                    "latency_ms": 30, "packet_loss_pct": 0},
        "disk": {"total_gb": 512, "free_gb": 200},
        "services": ALL_SERVICES_RUNNING,
        "system": {"cpu_pct": 96, "ram_pct": 91, "top_process": "backup_agent",
                   "uptime_days": 3, "pending_reboot": False},
    },
    # Not restarted for 41 days with updates waiting: the classic "restart required" case.
    "LAP-0503": {
        "network": {"connection": "wifi", "signal_dbm": -55, "dns": "ok",
                    "latency_ms": 40, "packet_loss_pct": 0},
        "disk": {"total_gb": 256, "free_gb": 90},
        "services": ALL_SERVICES_RUNNING,
        "system": {"cpu_pct": 64, "ram_pct": 78, "top_process": "update_installer",
                   "uptime_days": 41, "pending_reboot": True},
    },
    # VPN service stopped: "can't reach the shared drive from home".
    "LAP-0611": {
        "network": {"connection": "wifi", "signal_dbm": -45, "dns": "ok",
                    "latency_ms": 28, "packet_loss_pct": 0},
        "disk": {"total_gb": 512, "free_gb": 310},
        "services": {"outlook": "running", "vpn": "stopped",
                     "print_spooler": "running", "onedrive": "running"},
        "system": HEALTHY_SYSTEM,
    },
    # Two faults at once (weak Wi-Fi and nearly full disk): does the agent find both?
    "LAP-0724": {
        "network": {"connection": "wifi", "signal_dbm": -80, "dns": "ok",
                    "latency_ms": 290, "packet_loss_pct": 4},
        "disk": {"total_gb": 256, "free_gb": 6},
        "services": ALL_SERVICES_RUNNING,
        "system": HEALTHY_SYSTEM,
    },
}

PRINTERS: dict[str, dict] = {
    # Offline: "the printer isn't working".
    "PRN-0101": {"status": "offline", "error": None, "queued_jobs": 0},
    # Paper jam with jobs stuck in the queue.
    "PRN-0102": {"status": "online", "error": "paper_jam", "queued_jobs": 6},
    # Warning, not a failure: it still prints.
    "PRN-0103": {"status": "online", "error": "toner_low", "queued_jobs": 0},
    # Fully healthy.
    "PRN-0104": {"status": "online", "error": None, "queued_jobs": 0},
}

# ---------------------------------------------------------------------------
# Tool schemas (the "menu" shown to the LLM, OpenAI function-calling format)
# ---------------------------------------------------------------------------
# The LLM reads each description to decide WHEN to call a tool and HOW to fill
# the arguments. A schema is a request, not a guarantee: the LLM can still send
# bad arguments, so every call is validated in our own code before it runs.
# The ID format is described in words rather than a "pattern" keyword because
# some OpenAI-compatible providers reject or ignore "pattern".

DEVICE_ID_PARAM = {
    "type": "string",
    "description": "Device asset tag: LAP- or DESK- followed by 4 digits, e.g. LAP-0142.",
}

PRINTER_ID_PARAM = {
    "type": "string",
    "description": "Printer asset tag: PRN- followed by 4 digits, e.g. PRN-0101.",
}

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "check_network",
            "description": (
                "Run a read-only network check on one company device. Returns connection "
                "type, Wi-Fi signal strength, DNS status, latency and packet loss. Only call "
                "this when the user has given a device ID such as LAP-0142."
            ),
            "parameters": {
                "type": "object",
                "properties": {"device_id": DEVICE_ID_PARAM},
                "required": ["device_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_disk_space",
            "description": (
                "Run a read-only disk-space check on one company device. Returns total and "
                "free space in GB. Only call this when the user has given a device ID."
            ),
            "parameters": {
                "type": "object",
                "properties": {"device_id": DEVICE_ID_PARAM},
                "required": ["device_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_service_status",
            "description": (
                "Run a read-only check of whether one application service is running on a "
                "company device. Only call this when the user has given a device ID."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "device_id": DEVICE_ID_PARAM,
                    "service": {
                        "type": "string",
                        "enum": SERVICES,
                        "description": "The service to check.",
                    },
                },
                "required": ["device_id", "service"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_system_resources",
            "description": (
                "Run a read-only check of CPU and memory use on one company device. Returns "
                "CPU %, RAM %, the busiest process, days since last restart and whether a "
                "restart is pending for updates. Useful when a device is slow. Only call "
                "this when the user has given a device ID."
            ),
            "parameters": {
                "type": "object",
                "properties": {"device_id": DEVICE_ID_PARAM},
                "required": ["device_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_printer",
            "description": (
                "Run a read-only status check on one office printer. Returns whether it is "
                "online, any error (such as paper jam or low toner) and the number of queued "
                "jobs. Only call this when the user has given a printer ID such as PRN-0101."
            ),
            "parameters": {
                "type": "object",
                "properties": {"printer_id": PRINTER_ID_PARAM},
                "required": ["printer_id"],
            },
        },
    },
]

# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------
# Every argument the LLM sends is checked here before any mock check runs.
#Error messages are written for the LLM to read,
# so it can ask the user the right follow-up question.


class ToolArgumentError(ValueError):
    """Raised when the LLM sends an argument we refuse to run a check with."""


DEVICE_ID_PATTERN = re.compile(r"(LAP|DESK)-\d{4}")
PRINTER_ID_PATTERN = re.compile(r"PRN-\d{4}")


def _require_text(value, arg_name: str, example: str) -> str:
    """Checks the argument is present and is text; returns it trimmed."""
    if value is None:
        raise ToolArgumentError(f"Missing required argument '{arg_name}'.")
    if not isinstance(value, str):
        raise ToolArgumentError(f"'{arg_name}' must be text, e.g. {example}.")
    return value.strip()


def _validate_asset_id(value, arg_name: str, pattern: re.Pattern,
                       known_ids: dict, kind: str, expected: str, example: str) -> str:
    """Shared steps for device and printer IDs: present, text, normalised, format, exists."""
    asset_id = _require_text(value, arg_name, example).upper()

    # fullmatch: the WHOLE string must match, so "LAP-0142xyz" is rejected.
    if not pattern.fullmatch(asset_id):
        raise ToolArgumentError(
            f"'{value}' is not a valid {kind} ID. Expected {expected}, e.g. {example}."
        )

    # Deliberately does not list the valid IDs: the LLM must ask the user,
    # not pick some other device and "diagnose" it.
    if asset_id not in known_ids:
        raise ToolArgumentError(f"{kind.capitalize()} {asset_id} was not found in the asset register.")

    return asset_id


def validate_device_id(value) -> str:
    """Returns a clean device ID such as 'LAP-0142', or raises ToolArgumentError."""
    return _validate_asset_id(value, "device_id", DEVICE_ID_PATTERN, DEVICES,
                              kind="device", expected="LAP- or DESK- followed by 4 digits",
                              example="LAP-0142")


def validate_printer_id(value) -> str:
    """Returns a clean printer ID such as 'PRN-0101', or raises ToolArgumentError."""
    return _validate_asset_id(value, "printer_id", PRINTER_ID_PATTERN, PRINTERS,
                              kind="printer", expected="PRN- followed by 4 digits",
                              example="PRN-0101")


def validate_service(value) -> str:
    """Returns a clean service name such as 'outlook', or raises ToolArgumentError."""
    service = _require_text(value, "service", "outlook").lower()
    if service not in SERVICES:
        # Listing services is safe: they are not secrets and the user can choose.
        raise ToolArgumentError(
            f"Unknown service '{value}'. Allowed services: {', '.join(SERVICES)}."
        )
    return service


# ---------------------------------------------------------------------------
# Findings: simple fixed rules that turn raw values into plain-English problems
# ---------------------------------------------------------------------------
# The LLM explains these findings instead of interpreting raw numbers itself,
# so the diagnosis is the same on every run. An empty list means "no problem
# found". The thresholds are simplified rules of thumb for the mock data.

WEAK_SIGNAL_DBM = -70       # weaker (more negative) than this counts as weak Wi-Fi
HIGH_LATENCY_MS = 200
HIGH_PACKET_LOSS_PCT = 2
LOW_DISK_FREE_PCT = 10
HIGH_USAGE_PCT = 85         # for both CPU and RAM
LONG_UPTIME_DAYS = 30


def _network_findings(net: dict) -> list[str]:
    findings = []
    if net["dns"] != "ok":
        findings.append("DNS lookups are failing")
    # signal_dbm is None for wired (ethernet) devices, so only check it for Wi-Fi.
    if net["signal_dbm"] is not None and net["signal_dbm"] < WEAK_SIGNAL_DBM:
        findings.append(f"Weak Wi-Fi signal: {net['signal_dbm']} dBm")
    if net["latency_ms"] > HIGH_LATENCY_MS:
        findings.append(f"High latency: {net['latency_ms']} ms")
    if net["packet_loss_pct"] > HIGH_PACKET_LOSS_PCT:
        findings.append(f"Packet loss: {net['packet_loss_pct']}%")
    return findings


def _system_findings(system: dict) -> list[str]:
    findings = []
    if system["cpu_pct"] > HIGH_USAGE_PCT:
        findings.append(f"High CPU use: {system['cpu_pct']}% (busiest process: {system['top_process']})")
    if system["ram_pct"] > HIGH_USAGE_PCT:
        findings.append(f"High memory use: {system['ram_pct']}%")
    if system["pending_reboot"]:
        findings.append("A restart is pending to finish installing updates")
    if system["uptime_days"] > LONG_UPTIME_DAYS:
        findings.append(f"Not restarted for {system['uptime_days']} days")
    return findings


def _printer_findings(printer: dict) -> list[str]:
    findings = []
    if printer["status"] != "online":
        findings.append("Printer is offline")
    if printer["error"] is not None:
        findings.append(f"Printer reports an error: {printer['error'].replace('_', ' ')}")
    if printer["error"] is not None and printer["queued_jobs"] > 0:
        findings.append(f"{printer['queued_jobs']} jobs are waiting in the queue")
    return findings


# ---------------------------------------------------------------------------
# Mock system checks
# ---------------------------------------------------------------------------
# Each check: validate the arguments -> look up the synthetic record ->
# build a NEW result dict (so callers can never change the shared data) ->
# add findings. Unknown extra arguments from the LLM are simply ignored.

def check_network(args: dict) -> dict:
    device_id = validate_device_id(args.get("device_id"))
    result = {"device_id": device_id}
    result.update(DEVICES[device_id]["network"])
    result["findings"] = _network_findings(result)
    return result


def check_disk_space(args: dict) -> dict:
    device_id = validate_device_id(args.get("device_id"))
    disk = DEVICES[device_id]["disk"]
    # Computed here because LLMs are unreliable at arithmetic.
    free_pct = round(disk["free_gb"] / disk["total_gb"] * 100, 1)
    findings = []
    if free_pct < LOW_DISK_FREE_PCT:
        findings.append(f"Disk almost full: only {free_pct}% free")
    return {"device_id": device_id, "total_gb": disk["total_gb"],
            "free_gb": disk["free_gb"], "free_pct": free_pct, "findings": findings}


def check_service_status(args: dict) -> dict:
    device_id = validate_device_id(args.get("device_id"))
    service = validate_service(args.get("service"))
    status = DEVICES[device_id]["services"][service]
    findings = []
    if status != "running":
        findings.append(f"The {service} service is {status}")
    return {"device_id": device_id, "service": service, "status": status, "findings": findings}


def check_system_resources(args: dict) -> dict:
    device_id = validate_device_id(args.get("device_id"))
    result = {"device_id": device_id}
    result.update(DEVICES[device_id]["system"])
    result["findings"] = _system_findings(result)
    return result


def check_printer(args: dict) -> dict:
    printer_id = validate_printer_id(args.get("printer_id"))
    result = {"printer_id": printer_id}
    result.update(PRINTERS[printer_id])
    result["findings"] = _printer_findings(result)
    return result


# ---------------------------------------------------------------------------
# Single entry point used by the orchestrator
# ---------------------------------------------------------------------------

# Maps each tool name in TOOL_SCHEMAS to the function that runs it.
TOOL_FUNCTIONS = {
    "check_network": check_network,
    "check_disk_space": check_disk_space,
    "check_service_status": check_service_status,
    "check_system_resources": check_system_resources,
    "check_printer": check_printer,
}


def run_tool(name: str, args: dict) -> dict:
    """Runs one tool call. Never raises: always returns {"ok": True, "result": {...}}
    or {"ok": False, "error": "..."} so the conversation can carry on."""
    tool = TOOL_FUNCTIONS.get(name)
    if tool is None:
        return {"ok": False, "error": f"Unknown tool '{name}'."}
    if not isinstance(args, dict):
        return {"ok": False, "error": "Tool arguments must be a JSON object."}

    try:
        return {"ok": True, "result": tool(args)}
    except ToolArgumentError as error:
        # Expected: the LLM sent an argument we refuse. Its message is safe to show.
        return {"ok": False, "error": str(error)}
    except Exception:
        # Unexpected: a bug in a tool. Give a generic message (no stack trace to the
        # LLM) so one broken tool cannot crash the whole conversation.
        return {"ok": False, "error": f"Tool '{name}' failed unexpectedly."}

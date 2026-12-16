"""Minimal client for the AgiBot A3 Ultra HTTP JSON-RPC services (AimDK v3.3).

Only what the teleop needs:
* ``get_action()``: the motion-control action (PASSIVE, DAMPING, PD_STAND, MOTION, ...). Arm and
  hand joint commands are only accepted in MOTION. AgiBot asks to poll status at <= 0.2 Hz.
* ``software_estop()``: trigger the software emergency stop.

Mode *switching* is deliberately not implemented: the operator does it with AgiBot's tools.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass

MDU_IP = "10.42.10.12"
ADU_IP = "10.42.10.11"
MOTION_ACTION_URL = "http://{ip}:56322/rpc/aimdk.protocol.MotionControlActionService/GetAction"
ESTOP_URL = "http://{ip}:56422/rpc/aimdk.protocol.HalEmergencyService/SetEmergencyCommand"


def _post(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode() or "{}")


def _find_key(obj, key: str):
    """First value of ``key`` anywhere in a nested JSON object."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            found = _find_key(v, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _find_key(v, key)
            if found is not None:
                return found
    return None


def is_motion_action(action: str | None) -> bool:
    """True for the MOTION action, whatever prefix the enum name carries (e.g. "McAction_MOTION")."""
    return action is not None and re.search(r"(^|[_:.\s])MOTION$", str(action).strip()) is not None


@dataclass
class AgiBotRpc:
    mdu_ip: str = MDU_IP
    adu_ip: str = ADU_IP
    timeout: float = 1.0

    def get_action_raw(self) -> dict:
        return _post(MOTION_ACTION_URL.format(ip=self.mdu_ip), {}, self.timeout)

    def get_action(self) -> str | None:
        """Current action name (e.g. "MOTION"), or None if the reply has no ``current_action``."""
        action = _find_key(self.get_action_raw(), "current_action")
        if isinstance(action, dict):  # tolerate {"current_action": {"action": "..."}}
            action = _find_key(action, "action") or json.dumps(action)
        return None if action is None else str(action)

    def software_estop(self) -> dict:
        return _post(ESTOP_URL.format(ip=self.adu_ip), {"cmd": {"software_emergency_stop": True}}, self.timeout)

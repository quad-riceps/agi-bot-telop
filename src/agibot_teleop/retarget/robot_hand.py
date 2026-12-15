"""Robot-hand counterparts of the human hand keypoints (A3 Ultra dexterous hand).

Human finger names (``agibot_teleop.human``) are used as keys; the robot's "pinky" is the
human "little" finger.
"""

from __future__ import annotations

import mujoco
import numpy as np

from agibot_teleop import a3u
from agibot_teleop.human import FINGER_JOINTS, FINGERS, palm_frame

_P = {"left": "L", "right": "R"}
_ROBOT_FINGER = {"index": "index", "middle": "middle", "ring": "ring", "little": "pinky"}


def finger_base_body(side: str, finger: str) -> str:
    """First flexion link of a finger (its origin is the knuckle)."""
    return f"{_P[side]}_{_ROBOT_FINGER[finger]}_pip_link"


def finger_dip_body(side: str, finger: str) -> str:
    return f"{_P[side]}_{_ROBOT_FINGER[finger]}_dip_link"


def palm_point_body(side: str, finger: str) -> str:
    """Body whose origin is fixed on the palm at the finger's base (used for the palm frame)."""
    if finger == "middle":  # the middle finger has no ab/adduction joint
        return finger_base_body(side, finger)
    return f"{_P[side]}_{_ROBOT_FINGER[finger]}_abad_link"


def tip_site(side: str, finger: str) -> str:
    name = "pinky" if finger == "little" else finger
    return f"{_P[side]}_{name}_tip"


# Thumb keypoints matching the human thumb knuckle (CMC), MCP and IP joints.
def thumb_bodies(side: str) -> tuple[str, str, str]:
    p = _P[side]
    return f"{p}_thumb_roll_link", f"{p}_thumb_mcp_link", f"{p}_thumb_dip_link"


def _in_wrist(data: mujoco.MjData, wrist_id: int, p: np.ndarray) -> np.ndarray:
    R = data.xmat[wrist_id].reshape(3, 3)
    return R.T @ (p - data.xpos[wrist_id])


def robot_palm_rotation(model: mujoco.MjModel, data: mujoco.MjData, side: str) -> np.ndarray:
    """Palm frame orientation in the wrist (``<side>_wrist_yaw_Link``) frame.

    Requires up-to-date kinematics in ``data``. The palm points are fixed on the palm, so
    the result does not depend on the finger configuration.
    """
    w = model.body(a3u.WRIST_BODY[side]).id
    pts = {f: _in_wrist(data, w, data.body(palm_point_body(side, f)).xpos) for f in FINGERS}
    return palm_frame(np.zeros(3), pts["index"], pts["middle"], pts["ring"], pts["little"])


def robot_hand_keypoints(model: mujoco.MjModel, data: mujoco.MjData, side: str) -> np.ndarray:
    """(25, 3) keypoints of the robot hand in its wrist frame, in Vision Pro joint order.

    Used to synthesise "human" input from robot configurations (tests, synthetic source).
    """
    w = model.body(a3u.WRIST_BODY[side]).id
    body = lambda name: _in_wrist(data, w, data.body(name).xpos)
    site = lambda name: _in_wrist(data, w, data.site(name).xpos)
    k = np.zeros((25, 3))
    roll, mcp, dip = thumb_bodies(side)
    k[1], k[2], k[3], k[4] = body(roll), body(mcp), body(dip), site(tip_site(side, "thumb"))
    for f in FINGERS:
        meta, knuckle, inter_base, inter_tip, tip = FINGER_JOINTS[f]
        k[knuckle] = body(finger_base_body(side, f))
        k[inter_base] = body(finger_dip_body(side, f))
        k[tip] = site(tip_site(side, f))
        k[inter_tip] = 0.5 * (k[inter_base] + k[tip])
        k[meta] = 0.5 * (k[0] + k[knuckle])
    # The knuckles here are the pip-link origins, robot_palm_rotation uses the abad-link
    # origins; they differ only along the finger direction, so both palm frames agree.
    return k

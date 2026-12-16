"""Human hand data from the Vision Pro (avp_stream) and keypoint-based palm frames.

Conventions (avp_stream >= 2.50):
* ``<side>_wrist`` is a (1, 4, 4) pose in the AVP world frame (z-up, metres).
* ``<side>_fingers`` is (25, 4, 4), expressed in that wrist frame, joint order:
  wrist(0), thumb knuckle/intermediateBase/intermediateTip/tip (1-4), then for index,
  middle, ring and little: metacarpal, knuckle, intermediateBase, intermediateTip, tip.
* ``head`` is a (1, 4, 4) pose in the AVP world frame.

Only joint *positions* are used. Palm frames are built from keypoints the same way
for the human and the robot hand, so no visionOS joint-axis conventions are needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIDES = ("left", "right")

WRIST = 0
THUMB = (1, 2, 3, 4)  # knuckle (CMC), intermediateBase (MCP), intermediateTip (IP), tip
FINGERS = ("index", "middle", "ring", "little")
FINGER_JOINTS = {  # metacarpal, knuckle (MCP), intermediateBase (PIP), intermediateTip (DIP), tip
    "index": (5, 6, 7, 8, 9),
    "middle": (10, 11, 12, 13, 14),
    "ring": (15, 16, 17, 18, 19),
    "little": (20, 21, 22, 23, 24),
}
KNUCKLE = {f: FINGER_JOINTS[f][1] for f in FINGERS}
TIP = {"thumb": 4, **{f: FINGER_JOINTS[f][4] for f in FINGERS}}


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # np.cross has a lot of overhead for single 3-vectors (called several times per frame)
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def palm_frame(wrist: np.ndarray, index_mcp: np.ndarray, middle_mcp: np.ndarray,
               ring_mcp: np.ndarray, little_mcp: np.ndarray) -> np.ndarray:
    """Rotation matrix (columns = axes) of a palm frame defined by hand keypoints.

    x: wrist -> middle knuckle (along the fingers)
    z: normal of the palm plane, x cross (index side - little side)
    y: z cross x
    The same definition applied to a left and a right hand gives mirror-consistent frames.
    """
    x = middle_mcp - wrist
    x = x / np.linalg.norm(x)
    across = (index_mcp + middle_mcp) / 2 - (ring_mcp + little_mcp) / 2
    z = _cross(x, across)
    z = z / np.linalg.norm(z)
    y = _cross(z, x)
    return np.column_stack([x, y, z])


@dataclass
class HumanHand:
    wrist: np.ndarray       # (4, 4) wrist pose in the AVP world frame
    keypoints: np.ndarray   # (25, 3) joint positions in the wrist frame

    @property
    def palm_rotation_local(self) -> np.ndarray:
        """Palm frame orientation in the wrist frame."""
        k = self.keypoints
        return palm_frame(k[WRIST], k[KNUCKLE["index"]], k[KNUCKLE["middle"]], k[KNUCKLE["ring"]], k[KNUCKLE["little"]])

    def palm_pose_world(self) -> np.ndarray:
        """(4, 4) palm frame in the AVP world, origin at the wrist keypoint."""
        T = np.eye(4)
        T[:3, :3] = self.wrist[:3, :3] @ self.palm_rotation_local
        T[:3, 3] = self.wrist[:3, :3] @ self.keypoints[WRIST] + self.wrist[:3, 3]
        return T

    def keypoints_in_palm(self) -> np.ndarray:
        """(25, 3) keypoints in the palm frame (origin: wrist keypoint)."""
        R = self.palm_rotation_local
        return (self.keypoints - self.keypoints[WRIST]) @ R


@dataclass
class HumanFrame:
    head: np.ndarray                 # (4, 4) in the AVP world frame
    hands: dict[str, HumanHand]      # only sides with valid tracking


def _valid_pose(T: np.ndarray) -> bool:
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        return False
    R = T[:3, :3]
    return abs(np.linalg.det(R) - 1.0) < 0.05 and np.linalg.norm(T[:3, 3]) > 1e-6


def _valid_keypoints(k: np.ndarray) -> bool:
    # untracked hands come as all-identity joint matrices -> all keypoints at the origin
    return np.all(np.isfinite(k)) and np.ptp(k, axis=0).max() > 0.02


def parse_tracking(data) -> HumanFrame | None:
    """Convert ``VisionProStreamer.get_latest()`` output (TrackingData or dict) to a HumanFrame."""
    if data is None:
        return None
    head = np.asarray(data["head"]).reshape(-1, 4, 4)[0]
    hands = {}
    for side in SIDES:
        wrist = np.asarray(data[f"{side}_wrist"]).reshape(-1, 4, 4)[0]
        fingers = np.asarray(data[f"{side}_fingers"]).reshape(-1, 4, 4)
        if fingers.shape[0] < 25:
            continue
        keypoints = fingers[:25, :3, 3].copy()
        if _valid_pose(wrist) and _valid_keypoints(keypoints):
            hands[side] = HumanHand(wrist=wrist.copy(), keypoints=keypoints)
    return HumanFrame(head=head.copy(), hands=hands)

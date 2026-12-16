"""AgiBot A3 Ultra (P1.0, dexterous hands): model paths and joint groups.

Joint names follow the official A3/A3U model release (identical in URDF and MJCF),
so the same names are used for the MuJoCo sim and for the robot's ROS 2 interface.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "assets" / "agibot_a3u"

# Official model as released by AgiBot (vendored, unmodified apart from the added terrain/ file).
# Note: the P1.0 directory really contains a file named "t3d0"; see the model's README.
OFFICIAL_MJCF = ASSETS_DIR / "A3-A3U-robot-model" / "a3_ultra_p1d0" / "mjcf" / "a3_ultra_t3d0.xml"
OFFICIAL_URDF = ASSETS_DIR / "A3-A3U-robot-model" / "a3_ultra_p1d0" / "urdf" / "model.urdf"

# Fixed-base teleop scene generated from OFFICIAL_MJCF by scripts/build_a3u_scene.py.
TELEOP_SCENE = ASSETS_DIR / "scene_teleop.xml"
REAL_SCENE = ASSETS_DIR / "scene_real.xml"  # same robot, no table / objects (the real robot's twin)

SIDES = ("left", "right")
_HAND_PREFIX = {"left": "L", "right": "R"}

ARM_JOINTS: dict[str, tuple[str, ...]] = {
    side: tuple(
        f"{side}_{j}_joint"
        for j in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
    )
    for side in SIDES
}

# Actuated finger joints (10 per hand). The remaining 6 finger joints per hand are
# coupled to these through the model's mimic (equality) constraints.
HAND_JOINTS: dict[str, tuple[str, ...]] = {
    side: tuple(
        f"{_HAND_PREFIX[side]}_{j}_joint"
        for j in (
            "thumb_roll",
            "thumb_abad",
            "thumb_mcp",
            "index_abad",
            "index_pip",
            "middle_pip",
            "ring_abad",
            "ring_pip",
            "pinky_abad",
            "pinky_pip",
        )
    )
    for side in SIDES
}

HAND_COUPLED_JOINTS: dict[str, tuple[str, ...]] = {
    side: tuple(
        f"{_HAND_PREFIX[side]}_{j}_joint"
        for j in ("thumb_pip", "thumb_dip", "index_dip", "middle_dip", "ring_dip", "pinky_dip")
    )
    for side in SIDES
}

FINGERTIP_SITES: dict[str, tuple[str, ...]] = {
    side: tuple(f"{_HAND_PREFIX[side]}_{f}_tip" for f in ("thumb", "index", "middle", "ring", "pinky"))
    for side in SIDES
}

# Arm end-effector frame (last arm link; the hand is mounted on it).
WRIST_BODY = {side: f"{side}_wrist_yaw_Link" for side in SIDES}
SHOULDER_BODY = {side: f"{side}_shoulder_pitch_Link" for side in SIDES}
WRIST_CAMERA_MESHES = {side: f"{side}_hand_camera_Link" for side in SIDES}  # visual only in the official model

WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
HEAD_JOINTS = ("head_yaw_joint", "ultra_head_pitch_joint")
LEG_JOINTS = tuple(
    f"{side}_{j}_joint"
    for side in SIDES
    for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
)
FREE_JOINT = "free_joint"
BASE_BODY = "pelvis_link"
TORSO_BODY = "torso_Link"

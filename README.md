# agi-bot-teleop

Apple Vision Pro teleoperation of the **AgiBot A3 Ultra** (P1.0, dexterous hands): first in MuJoCo, then on the real robot over ROS 2.
Only the **arms and hands** are controlled. The robot hangs in a gantry; legs, waist and head are held fixed.

Hand/head tracking comes from the *Tracking Streamer* visionOS app via [`avp_stream`](https://github.com/Improbable-AI/VisionProTeleop).

## Setup

```bash
uv sync --all-extras                      # Python 3.12 env with avp_stream, mujoco, USD converter, mink
scripts/fetch_upstream_examples.sh        # optional: VisionProTeleop reference examples + demo assets
```

On the Vision Pro, install **Tracking Streamer** from the App Store, start it and note the IP address it shows. PC and headset must be on the same network.

## Run

```bash
uv run scripts/teleop_a3u_sim.py --ip <AVP_IP>                             # teleoperate the sim robot with the AVP
uv run scripts/teleop_a3u_sim.py                                           # same pipeline, synthetic hands (no headset)
uv run python -m mujoco.viewer --mjcf=assets/agibot_a3u/scene_teleop.xml   # inspect the scene
uv run scripts/sim_a3u.py --motion wave                                    # scripted test motion (hold | wave | grasp)
uv run pytest                                                              # scene, retargeting and teleop checks
```

### Teleoperating

1. Start Tracking Streamer on the Vision Pro, then `uv run scripts/teleop_a3u_sim.py --ip <AVP_IP>`.
2. Hold both hands in front of you like the robot's home pose (forearms forward, palms facing each other) and keep still.
   After 1 s the scene is **placed automatically**: the robot stands on the floor at its real size (shoulders at 1.42 m), faces where you face, and its palms are at your palms' horizontal position. `--place-height hands` also lifts or sinks it so its palms are exactly on yours (the old behaviour). Then it is sent to the headset, which takes a few seconds to appear.
3. After a 3 s countdown (both hands tracked) the robot follows. The robot hands stay on top of your real hands (absolute mapping).
   Your palm orientation is copied. Finger shapes are retargeted; pinching thumb and finger closes the robot fingertips onto each other.
4. If a hand loses tracking, that arm and hand hold still. When tracking returns they blend back onto your hand over 1.5 s.
   **Space** in the MuJoCo viewer pauses/resumes. **Backspace** resets the scene.
   The local viewer is off with `--ip` (the scene is in the headset); add `--viewer` to open it.
5. Manual placement instead: `--place X Y Z YAW` (headset frame, z-up, metres). It uses relative, clutched hand motion (`--scale` to amplify); `--mapping absolute` keeps absolute positions.
6. Lag: the loop must finish one 10 ms control tick (teleop + 10 sim steps) in real time. If it can't, it skips sim time and prints `[warn] loop too slow ... (ms per 10 ms tick: tracking, teleop, sim, stream)`. On a laptop, plug it in and set the power mode to Performance. In power-saving modes the CPU clocks down between ticks and every tick takes about twice as long.

## Layout

| Path | What |
|---|---|
| `assets/agibot_a3u/A3-A3U-robot-model/` | Official AgiBot A3 Ultra P1.0 model (URDF + MJCF + meshes), vendored unmodified. Mulan PSL v2. `terrain/mujoco/flat.xml` was added because the release's MJCF includes it but doesn't ship it. |
| `assets/agibot_a3u/scene_teleop.xml` | **Generated** fixed-base teleop scene. Rebuild with `uv run scripts/build_a3u_scene.py`. |
| `src/agibot_teleop/a3u.py` | Joint groups / frames of the A3 Ultra (shared by the sim and the real-robot backend). |
| `src/agibot_teleop/sim/scene.py` | Builds the teleop scene from the official MJCF (MjSpec). |
| `src/agibot_teleop/sim/a3u_sim.py` | Sim wrapper: per-side arm (7) / hand (10) joint-position targets. |
| `src/agibot_teleop/human.py` | Vision Pro tracking data → hands with keypoints, keypoint-based palm frames. |
| `src/agibot_teleop/retarget/arm.py` | Palm pose targets → 2 × 7 arm joints (mink diff-IK, velocity + self-collision limits). |
| `src/agibot_teleop/retarget/hand.py` | Hand keypoints → 10 hand joints (finger-vector + pinch matching, damped Gauss-Newton). |
| `src/agibot_teleop/teleop.py` | Backend-independent teleop core: engage/clutch state machine, frame alignment, soft start. |
| `src/agibot_teleop/synthetic.py` | Synthetic Vision Pro input for headset-free testing. |
| `scripts/` | Entry points. |
| `examples/`, `assets/mujoco_demos/` | Upstream VisionProTeleop examples (git-ignored, see fetch script). |

## Teleop scene (vs. the official model)

* No free joint: the pelvis is fixed with the feet 5 cm above the floor (gantry).
* Legs, waist and head are locked at zero. Use `build_a3u_scene.py --unlock-waist --unlock-head` to keep them actuated.
* The official model's wrist cameras are removed because our robot has none. Use `build_a3u_scene.py --wrist-cameras` to keep them.
* Arm and finger actuators are joint-position servos: `kp = torque limit / 0.1 rad` (arms) or `/ 0.2 rad` (fingers), critically damped, clipped to the joint ranges. The torque limits come from the official model (e.g. shoulder 60 Nm, wrist 6 Nm, finger 1.8 Nm).
* Gravity compensation on arms and hands, taken from the same torque budget.
* 10 actuated joints per hand. The other 6 finger joints follow through the model's mimic constraints.
* Table with a cube and a bottle, and a `home` keyframe (forearms forward, hands open).

## Roadmap

1. ✅ Teleop-ready sim scene of the A3 Ultra
2. ✅ Retargeting: AVP palm poses → arm joints (diff-IK with `mink`), AVP finger keypoints → 10 hand joints, scene streamed into the AVP
3. ⬜ Backend split (sim / real, same interface) + safety layer (deadman gesture, workspace limits, command watchdog). Joint-velocity limits, soft start and hold-on-tracking-loss already exist.
4. ⬜ ROS 2 backend for the real robot (in gantry), head-camera video into the AVP

## How the retargeting works

* **Palm frames from keypoints.** Human and robot palm frames are built the same way from the wrist and the four knuckles.
  x points along the fingers, z is the palm normal. This way no visionOS joint-axis conventions are needed, and human palm orientations are valid robot targets directly.
* **Arms:** `mink` differential IK on an arm-only copy of the scene (14 joints).
  It tracks a `<side>_palm` site on each wrist, with a small posture task towards home for the redundant elbow, joint and velocity limits (2 rad/s), and collision avoidance of forearms/hands against the torso and each other.
  A side without tracking is frozen.
* **Hands:** per finger, the knuckle→tip vector normalised by finger length, so the result is independent of hand size.
  For the thumb, the CMC→MCP direction plus MCP→tip and CMC→tip vectors normalized by chain length, like the fingers. The robot thumb's proportions differ from a human's, so absolute lengths would curl it.
  Thumb→fingertip pinch terms switch on below 6 cm and pull the robot tips together below 1.5 cm.
  The solver does 3 damped Gauss-Newton steps per frame with box-constraint handling. The 6 coupled joints per hand go into the Jacobian through the model's mimic polynomials.
  If the fit is clearly bad (thumb local minimum), it re-seeds the thumb.
* **Checked without a headset** (`tests/test_retarget.py`):
  * The hand reproduces robot-generated hand shapes to about 2 mm at the fingertips.
  * The arm IK reaches reachable palm poses to under 3 mm.
  * The synthetic end-to-end run tracks the palm motion to a few mm.
  * Per 100 Hz step: about 1 ms IK, about 1.3 ms per hand, about 1.5 ms physics.

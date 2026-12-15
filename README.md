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
uv run python -m mujoco.viewer --mjcf=assets/agibot_a3u/scene_teleop.xml   # inspect the scene
uv run scripts/sim_a3u.py --motion wave                                    # scripted test motion (hold | wave | grasp)
uv run scripts/sim_a3u.py --motion grasp --ip <AVP_IP>                     # same, also shown in the Vision Pro
uv run pytest                                                              # scene / actuator checks
```

## Layout

| Path | What |
|---|---|
| `assets/agibot_a3u/A3-A3U-robot-model/` | Official AgiBot A3 Ultra P1.0 model (URDF + MJCF + meshes), vendored unmodified. Mulan PSL v2. `terrain/mujoco/flat.xml` was added because the release's MJCF includes it but doesn't ship it. |
| `assets/agibot_a3u/scene_teleop.xml` | **Generated** fixed-base teleop scene. Rebuild with `uv run scripts/build_a3u_scene.py`. |
| `src/agibot_teleop/a3u.py` | Joint groups / frames of the A3 Ultra (shared by the sim and the real-robot backend). |
| `src/agibot_teleop/sim/scene.py` | Builds the teleop scene from the official MJCF (MjSpec). |
| `src/agibot_teleop/sim/a3u_sim.py` | Sim wrapper: per-side arm (7) / hand (10) joint-position targets. |
| `scripts/` | Entry points. |
| `examples/`, `assets/mujoco_demos/` | Upstream VisionProTeleop examples (git-ignored, see fetch script). |

## Teleop scene (vs. the official model)

* No free joint: the pelvis is fixed with the feet 5 cm above the floor (gantry).
* Legs, waist and head are locked at zero. Use `build_a3u_scene.py --unlock-waist --unlock-head` to keep them actuated.
* Arm and finger actuators are joint-position servos: `kp = torque limit / 0.1 rad` (arms) or `/ 0.2 rad` (fingers), critically damped, clipped to the joint ranges. The torque limits come from the official model (e.g. shoulder 60 Nm, wrist 6 Nm, finger 1.8 Nm).
* Gravity compensation on arms and hands, taken from the same torque budget.
* 10 actuated joints per hand. The other 6 finger joints follow through the model's mimic constraints.
* Table with a cube and a bottle, and a `home` keyframe (forearms forward, hands open).

## Roadmap

1. ✅ Teleop-ready sim scene of the A3 Ultra
2. ⬜ Retargeting: AVP wrist poses → arm joints (diff-IK with `mink`), AVP finger joints → 10 hand joints, scene streamed into the AVP
3. ⬜ Backend split (sim / real, same interface) + safety layer (deadman, rate limits, workspace limits, soft start)
4. ⬜ ROS 2 backend for the real robot (in gantry), head-camera video into the AVP

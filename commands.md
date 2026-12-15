# Commands

Setup (once):
```bash
uv sync --all-extras                  # core + USD conversion (sim in AR) + mink diff-IK
scripts/fetch_upstream_examples.sh    # upstream VisionProTeleop examples/ + assets (git-ignored)
```
On the Vision Pro: open **Tracking Streamer**, press Start, note the IP.
`export AVP_IP=10.194.4.42`

## AgiBot A3 Ultra
```bash
uv run scripts/teleop_a3u_sim.py --ip $AVP_IP                              # teleop in sim, scene shown in the AVP
uv run scripts/teleop_a3u_sim.py --ip $AVP_IP --viewer                     # + MuJoCo viewer on this machine
uv run scripts/teleop_a3u_sim.py --ip $AVP_IP --no-ar --viewer             # teleop, local viewer only
uv run scripts/teleop_a3u_sim.py --ip $AVP_IP --place 1.0 0 0 90 --scale 1.3   # fixed placement, clutched motion
uv run scripts/teleop_a3u_sim.py --ip $AVP_IP --smoothing 0 --max-joint-vel 6   # snappier (default 0.2 / 4 rad/s)
uv run scripts/teleop_a3u_sim.py                                           # synthetic hands, no headset
uv run python -m mujoco.viewer --mjcf=assets/agibot_a3u/scene_teleop.xml   # look at the teleop scene
uv run scripts/build_a3u_scene.py                                          # regenerate it after changing scene.py
uv run scripts/sim_a3u.py --motion hold|wave|grasp                         # scripted motion, MuJoCo viewer
uv run scripts/sim_a3u.py --motion wave --ip $AVP_IP                       # + streamed into the AVP
uv run scripts/sim_a3u.py --ip $AVP_IP --place 1.5 0 0 180                 # move/rotate the scene in the room
uv run pytest
```

## Upstream examples (after fetch_upstream_examples.sh)

Connection check:
```bash
uv run examples/00_hand_streaming.py --ip $AVP_IP        # prints head/wrist/finger poses
uv run examples/01_visualize_hand_callback.py --ip $AVP_IP
uv run examples/02_visualize_hand_direct.py --ip $AVP_IP
```

Video / audio back to the headset:
```bash
uv run examples/03_visualize_hand_with_audio_callback.py --ip $AVP_IP
uv run examples/04_stereo_depth_visualization.py --ip $AVP_IP
uv run examples/05_text_scroller_callback.py --ip $AVP_IP
uv run examples/06_stream_from_camera.py --ip $AVP_IP        # needs a webcam
uv run examples/07_process_frames.py --ip $AVP_IP            # needs a webcam
uv run examples/08_stream_audio_file.py --ip $AVP_IP --audio examples/sample.mp3
uv run examples/17_maker_detection_streaming.py --ip $AVP_IP
uv run examples/19_logitech_muse_stylus.py --ip $AVP_IP
```

MuJoCo sim teleop (scene rendered inside the AVP):
```bash
uv run examples/09_mujoco_streaming.py --viewer mujoco
uv run examples/09_mujoco_streaming.py --viewer ar --ip $AVP_IP
uv run examples/10_teleop_osc_franka.py --ip $AVP_IP
uv run examples/11_diffik_aloha.py --ip $AVP_IP
uv run examples/12_diffik_shadow_hand.py --ip $AVP_IP
```

Isaac Lab examples 13–16 need an Isaac Lab environment (not this uv env).

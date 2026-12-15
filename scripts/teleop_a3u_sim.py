"""Teleoperate the simulated A3 Ultra (arms + dexterous hands) with the Apple Vision Pro.

    uv run scripts/teleop_a3u_sim.py --ip 10.194.4.42          # AVP hand tracking, scene shown in the AVP
    uv run scripts/teleop_a3u_sim.py                           # synthetic hands (no headset), local viewer

Start: hold both hands in front of you (forearms forward, palms facing each other, like the
robot's home pose). After a 3 s countdown the robot follows; the direction you face at that
moment becomes the robot's forward direction.
Space (in the MuJoCo viewer): pause / resume (clutch, re-anchors on resume). Backspace: reset.
"""

import argparse
import time

import mujoco
import numpy as np

from agibot_teleop import a3u
from agibot_teleop.human import parse_tracking
from agibot_teleop.sim.a3u_sim import A3USim
from agibot_teleop.teleop import A3UTeleop, State, TeleopConfig

CONTROL_DT = 0.01  # 100 Hz
VIEW_DT = 1 / 60
KEY_SPACE, KEY_BACKSPACE = 32, 259


def draw_targets(viewer, targets: dict[str, np.ndarray], engaged: bool) -> None:
    scn = viewer.user_scn
    scn.ngeom = 0
    rgba = np.array([0.1, 0.9, 0.2, 0.8] if engaged else [0.9, 0.6, 0.1, 0.8])
    for T in targets.values():
        if scn.ngeom + 2 > scn.maxgeom:
            break
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.015, 0, 0]), T[:3, 3], np.eye(3).flatten(), rgba)
        scn.ngeom += 1
        g = scn.geoms[scn.ngeom]  # arrow along the palm x axis (towards the fingers)
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).flatten(), rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.006, T[:3, 3], T[:3, 3] + 0.08 * T[:3, 0])
        scn.ngeom += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", default=None, help="Vision Pro IP (or room code). Without it: synthetic hands")
    parser.add_argument("--port", type=int, default=50051, help="MuJoCo-AR gRPC port on the AVP")
    parser.add_argument("--place", type=float, nargs=4, default=[0.0, 0.0, 0.0, 0.0],
                        metavar=("X", "Y", "Z", "YAW_DEG"), help="scene placement in the AVP frame")
    parser.add_argument("--no-ar", action="store_true", help="with --ip: use hand tracking only, don't show the scene in the AVP")
    parser.add_argument("--scale", type=float, default=1.0, help="human -> robot palm motion scale")
    parser.add_argument("--countdown", type=float, default=3.0, help="seconds to hold still before engaging")
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args()

    sim = A3USim()
    teleop = A3UTeleop(sim.xml_path, TeleopConfig(position_scale=args.scale, engage_countdown=args.countdown))

    def sync_teleop():
        teleop.reset({s: sim.arm_positions(s) for s in a3u.SIDES}, {s: sim.hand_positions(s) for s in a3u.SIDES})

    sync_teleop()

    streamer = synthetic = None
    if args.ip:
        from avp_stream import VisionProStreamer

        streamer = VisionProStreamer(ip=args.ip, record=False)
        if not args.no_ar:
            streamer.configure_mujoco(xml_path=str(sim.xml_path), model=sim.model, data=sim.data,
                                      relative_to=list(args.place), grpc_port=args.port)
            streamer.start_webrtc()
    else:
        from agibot_teleop.synthetic import SyntheticHuman

        synthetic = SyntheticHuman(sim.model, yaw_deg=90.0, start_delay=args.countdown + 2.0)
        print("No --ip: using synthetic hands")

    keys: list[int] = []
    viewer = None
    if not args.no_viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=keys.append)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = sim.model.camera("overview").id

    print("Hold both hands in front of you (palms facing each other). Space: pause/resume, Ctrl+C: quit")
    steps = max(1, round(CONTROL_DT / sim.timestep))
    start = time.perf_counter()
    last_view, last_state, last_count = 0.0, None, None
    cmd = None
    try:
        while viewer is None or viewer.is_running():
            wall = time.perf_counter() - start
            if args.duration is not None and wall > args.duration:
                break
            while keys:
                key = keys.pop(0)
                if key == KEY_SPACE:
                    teleop.toggle_pause()
                elif key == KEY_BACKSPACE:
                    sim.reset()
                    sync_teleop()

            budget = 5  # at most 50 ms of catch-up per iteration
            while sim.time < wall and budget > 0:
                if streamer is not None:
                    frame = parse_tracking(streamer.get_latest())
                else:
                    frame = synthetic.frame(sim.time)
                cmd = teleop.update(frame, sim.time, CONTROL_DT)
                for s in a3u.SIDES:
                    sim.set_arm_targets(s, cmd.arm[s])
                    sim.set_hand_targets(s, cmd.hand[s])
                sim.step(steps)
                budget -= 1

            if cmd is not None:
                if cmd.state != last_state:
                    print(f"[{sim.time:6.1f}s] {cmd.state.value}")
                    last_state = cmd.state
                if cmd.countdown is not None and int(np.ceil(cmd.countdown)) != last_count:
                    last_count = int(np.ceil(cmd.countdown))
                    print(f"          engaging in {last_count} ...")
            if viewer is not None and wall - last_view >= VIEW_DT:
                if cmd is not None:
                    draw_targets(viewer, cmd.palm_targets, cmd.state == State.ENGAGED)
                viewer.sync()
                last_view = wall
            if streamer is not None and not args.no_ar:
                streamer.update_sim()
            time.sleep(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()
    rtf = sim.time / max(time.perf_counter() - start, 1e-9)
    print(f"Stopped at sim time {sim.time:.1f}s (real-time factor {rtf:.2f})")


if __name__ == "__main__":
    main()

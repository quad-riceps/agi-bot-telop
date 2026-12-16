"""Teleoperate the simulated A3 Ultra (arms + dexterous hands) with the Apple Vision Pro.

    uv run scripts/teleop_a3u_sim.py --ip 10.194.4.42            # AVP hand tracking, scene shown in the AVP
    uv run scripts/teleop_a3u_sim.py --ip 10.194.4.42 --viewer   # + local MuJoCo viewer on this machine
    uv run scripts/teleop_a3u_sim.py                             # synthetic hands (no headset), local viewer

Start: hold both hands in front of you (forearms forward, palms facing each other, like the
robot's home pose) and keep them still.
* With --ip (and the scene in the AVP): after 1 s the scene is placed so the robot faces
  where you face, stands on the floor, and its palms are in front of / under yours (same
  horizontal position; --place-height hands also matches the height), then it is sent to the
  headset. The robot hands then follow your hands at their absolute position.
* With --place X Y Z YAW: fixed placement, relative (clutched) hand motion.
After a 3 s countdown with both hands tracked, the robot follows.
Space (in the MuJoCo viewer): pause / resume (clutch, re-anchors on resume). Backspace: reset.
"""

import argparse
import time

import mujoco
import numpy as np

from agibot_teleop import a3u
from agibot_teleop.human import parse_tracking
from agibot_teleop.sim.a3u_sim import A3USim
from agibot_teleop.retarget.arm import ArmIKConfig
from agibot_teleop.teleop import A3UTeleop, SceneAligner, State, TeleopConfig, pose, rot_z, yaw_placement

CONTROL_DT = 0.01  # 100 Hz
MAX_LAG = 0.05     # [s] if the sim falls further behind the wall clock, skip ahead instead of lagging
VIEW_DT = 1 / 60
STREAM_HZ = 90     # pose stream to the AVP (its display rate); the sim changes at 100 Hz anyway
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
    parser.add_argument("--place", type=float, nargs=4, default=None, metavar=("X", "Y", "Z", "YAW_DEG"),
                        help="fixed scene placement in the AVP frame (default: automatic, robot overlays you)")
    parser.add_argument("--place-height", choices=["floor", "hands"], default="floor",
                        help="automatic placement: robot standing on the floor (default) or lifted/sunk so its palms are on yours")
    parser.add_argument("--mapping", choices=["absolute", "relative"], default=None,
                        help="palm position mapping (default: absolute with automatic placement, else relative)")
    parser.add_argument("--no-ar", action="store_true", help="with --ip: use hand tracking only, don't show the scene in the AVP")
    parser.add_argument("--scale", type=float, default=1.0, help="human -> robot palm motion scale")
    parser.add_argument("--countdown", type=float, default=3.0, help="seconds to hold still before engaging")
    parser.add_argument("--smoothing", type=float, default=0.2, help="palm target low-pass (0 = off, ->1 = slow)")
    parser.add_argument("--max-joint-vel", type=float, default=2.0,
                        help="arm joint speed limit in the IK [rad/s] (keep low on the real robot)")
    parser.add_argument("--viewer", action=argparse.BooleanOptionalAction, default=None,
                        help="local MuJoCo viewer on this machine (default: on without --ip, off with --ip)")
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args()

    sim = A3USim()
    show_ar = args.ip is not None and not args.no_ar
    auto_place = args.place is None and (show_ar or args.ip is None)  # synthetic mode exercises it too
    mapping = args.mapping or ("absolute" if auto_place else "relative")
    if mapping == "absolute" and not auto_place and args.place is None:
        parser.error("--mapping absolute needs the scene placement (automatic or --place)")
    teleop = A3UTeleop(sim.xml_path, TeleopConfig(
        position_scale=args.scale,
        engage_countdown=args.countdown,
        smoothing=args.smoothing,
        mapping=mapping,
        arm=ArmIKConfig(max_joint_velocity=args.max_joint_vel),
    ))
    show_viewer = args.viewer if args.viewer is not None else args.ip is None

    def sync_teleop():
        teleop.reset({s: sim.arm_positions(s) for s in a3u.SIDES}, {s: sim.hand_positions(s) for s in a3u.SIDES})

    sync_teleop()

    streamer = synthetic = None
    if args.ip:
        from avp_stream import VisionProStreamer

        streamer = VisionProStreamer(ip=args.ip, record=False)
        read_frame = lambda t: parse_tracking(streamer.get_latest())
    else:
        from agibot_teleop.synthetic import SyntheticHuman

        # a user standing somewhere in the room, facing +y (like the AVP's start direction)
        synthetic = SyntheticHuman(sim.model, yaw_deg=90.0, start_delay=args.countdown + 3.0, origin=(0.4, -0.3, 0.0))
        read_frame = synthetic.frame
        print("No --ip: using synthetic hands")

    # Scene placement in the AVP world (robot frame -> AVP world).
    world_from_robot = None
    if args.place is not None:
        x, y, z, yaw = args.place
        world_from_robot = pose(rot_z(np.radians(yaw)), np.array([x, y, z]))
    elif auto_place:
        print("Hold both hands in front of you (forearms forward, palms facing each other) and keep still ...")
        aligner = SceneAligner({s: teleop.arm_ik.palm_pose(s) for s in a3u.SIDES},
                               floor_z=0.0 if args.place_height == "floor" else None)
        t0 = time.perf_counter()
        while world_from_robot is None:
            t = time.perf_counter() - t0
            world_from_robot = aligner.update(read_frame(t), t)
            time.sleep(0.01)
        print("Scene placed at [x y z yaw] = [{:.2f} {:.2f} {:.2f} {:.0f}]".format(*yaw_placement(world_from_robot)))
    if world_from_robot is not None:
        teleop.set_world_from_robot(world_from_robot)
    if show_ar:
        streamer.configure_mujoco(xml_path=str(sim.xml_path), model=sim.model, data=sim.data,
                                  relative_to=yaw_placement(world_from_robot) if world_from_robot is not None else None,
                                  grpc_port=args.port, streaming_hz=STREAM_HZ)
        # configure_mujoco() silently switches hand tracking to the scene ("sim") frame, i.e. it
        # pre-applies inv(world_from_robot). The teleop applies that itself, so keep tracking in
        # the AVP world frame or the targets get rotated by the placement yaw twice.
        streamer.set_origin("avp")
        streamer.start_webrtc()

    keys: list[int] = []
    viewer = None
    if show_viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=keys.append)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = sim.model.camera("overview").id

    print("Hold both hands in front of you (palms facing each other). Space: pause/resume, Ctrl+C: quit")
    steps = max(1, round(CONTROL_DT / sim.timestep))
    start = time.perf_counter()
    last_view, last_state, last_count = 0.0, None, None
    cmd = None
    skipped, last_skip_report = 0.0, 0.0
    # [s] time spent per section since the last lag report, to see where a slow loop goes
    timing = dict.fromkeys(("tracking", "teleop", "sim", "stream"), 0.0)
    ticks = 0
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

            # Stay real time: never accumulate delay. If the loop fell behind (slow machine,
            # GC, window resize, ...), jump the clock instead of replaying old time.
            behind = wall - sim.time
            if behind > MAX_LAG:
                start += behind - CONTROL_DT
                wall = time.perf_counter() - start
                skipped += behind - CONTROL_DT
                if wall - last_skip_report > 2.0:
                    per_tick = ", ".join(f"{k} {1000 * v / max(ticks, 1):.1f}" for k, v in timing.items())
                    print(f"[warn] loop too slow, skipped {skipped * 1000:.0f} ms of sim time so far "
                          f"(ms per {CONTROL_DT * 1000:.0f} ms tick: {per_tick})")
                    timing = dict.fromkeys(timing, 0.0)
                    ticks = 0
                    last_skip_report = wall

            stepped = False
            if sim.time < wall:  # a control tick is due
                t0 = time.perf_counter()
                frame = read_frame(sim.time) if streamer is not None else None
                timing["tracking"] += time.perf_counter() - t0
            budget = 5
            while sim.time < wall and budget > 0:
                t0 = time.perf_counter()
                if synthetic is not None:
                    frame = read_frame(sim.time)
                cmd = teleop.update(frame, sim.time, CONTROL_DT)
                t1 = time.perf_counter()
                for s in a3u.SIDES:
                    sim.set_arm_targets(s, cmd.arm[s])
                    sim.set_hand_targets(s, cmd.hand[s])
                sim.step(steps)
                timing["teleop"] += t1 - t0
                timing["sim"] += time.perf_counter() - t1
                ticks += 1
                budget -= 1
                stepped = True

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
            if stepped and streamer is not None and not args.no_ar:
                # once per control tick: the poses only change when the sim steps
                t0 = time.perf_counter()
                streamer.update_sim()
                timing["stream"] += time.perf_counter() - t0
            time.sleep(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()
    print(f"Stopped at sim time {sim.time:.1f}s, skipped {skipped * 1000:.0f} ms to stay real time")


if __name__ == "__main__":
    main()

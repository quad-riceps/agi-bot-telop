"""Run the fixed-base A3 Ultra teleop scene in real time, optionally streamed into the Vision Pro.

No hand tracking yet (phase 2): the arms/hands follow a scripted test motion.

    uv run scripts/sim_a3u.py                         # hold the home pose in the MuJoCo viewer
    uv run scripts/sim_a3u.py --motion wave           # both arms move
    uv run scripts/sim_a3u.py --motion grasp          # hands open / close
    uv run scripts/sim_a3u.py --motion wave --ip 10.194.4.42           # + show the scene in the AVP
    uv run scripts/sim_a3u.py --ip 10.194.4.42 --place 1.0 0 0 180     # place it elsewhere in the room
"""

import argparse
import time

import numpy as np

from agibot_teleop import a3u
from agibot_teleop.sim.a3u_sim import A3USim

CONTROL_DT = 0.01  # command update period [s] (100 Hz), physics runs at the model timestep
VIEW_DT = 1 / 60


def closed_hand(sim: A3USim, side: str, amount: float = 0.9) -> np.ndarray:
    """Fist-like target: flexion / thumb joints towards their far limit, finger spread at zero."""
    lo, hi = sim.hand_limits(side)
    far = np.where(np.abs(hi) > np.abs(lo), hi, lo)
    target = amount * far
    for i, name in enumerate(a3u.HAND_JOINTS[side]):
        if name.endswith(("index_abad_joint", "ring_abad_joint", "pinky_abad_joint")):
            target[i] = 0.0
    return target


def command(sim: A3USim, motion: str, t: float) -> None:
    if motion == "hold":
        return
    if motion == "wave":
        w = 2 * np.pi * 0.25  # one cycle every 4 s
        ramp = min(1.0, t / 1.0)  # ease in from the home pose
        for k, side in enumerate(a3u.SIDES):
            phase = np.pi * k
            s = ramp * np.sin(w * t + phase)
            # order: shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw
            sign = 1.0 if side == "left" else -1.0
            q = np.array([
                -0.35 * (1 - np.cos(w * t + phase)) * ramp,  # lift the arm forward
                sign * 0.15 * ramp,                           # slightly out
                0.3 * s,
                -0.4 * ramp - 0.25 * s,                       # forearm up (negative = flex)
                0.6 * s,
                0.3 * s,
                0.3 * s,
            ])
            sim.set_arm_targets(side, q)
        return
    if motion == "grasp":
        alpha = 0.5 * (1 - np.cos(2 * np.pi * 0.3 * t))  # 0 = open, 1 = closed
        for side in a3u.SIDES:
            sim.set_hand_targets(side, alpha * closed_hand(sim, side))
        return
    raise ValueError(motion)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--motion", choices=["hold", "wave", "grasp"], default="hold")
    parser.add_argument("--ip", default=None, help="Vision Pro IP (or room code): also stream the scene into the AVP")
    parser.add_argument("--port", type=int, default=50051, help="MuJoCo-AR gRPC port on the AVP")
    parser.add_argument(
        "--place",
        type=float,
        nargs=4,
        default=[0.0, 0.0, 0.0, 0.0],
        metavar=("X", "Y", "Z", "YAW_DEG"),
        help="where the scene origin (floor below the robot) is placed in the AVP frame (z-up, metres)",
    )
    parser.add_argument("--no-viewer", action="store_true", help="no local MuJoCo window")
    parser.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    args = parser.parse_args()

    sim = A3USim()
    steps_per_control = max(1, round(CONTROL_DT / sim.timestep))

    streamer = None
    if args.ip:
        from avp_stream import VisionProStreamer

        streamer = VisionProStreamer(ip=args.ip, record=False)
        streamer.configure_mujoco(
            xml_path=str(sim.xml_path),
            model=sim.model,
            data=sim.data,
            relative_to=list(args.place),
            grpc_port=args.port,
        )
        streamer.start_webrtc()

    viewer = None
    if not args.no_viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = sim.model.camera("overview").id

    print(f"Running '{args.motion}' (Ctrl+C to stop)")
    start = time.perf_counter()
    last_view = 0.0
    try:
        while viewer is None or viewer.is_running():
            wall = time.perf_counter() - start
            if args.duration is not None and wall > args.duration:
                break
            # Advance physics to the wall clock (at most 50 ms per iteration if we fall behind).
            budget = 5
            while sim.time < wall and budget > 0:
                command(sim, args.motion, sim.time)
                sim.step(steps_per_control)
                budget -= 1
            if viewer is not None and wall - last_view >= VIEW_DT:
                viewer.sync()
                last_view = wall
            if streamer is not None:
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

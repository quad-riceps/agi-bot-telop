"""The AVP teleop loop, shared by the sim (``scripts/teleop_a3u_sim.py``) and the real robot
(``scripts/teleop_a3u_real.py``).

Per 10 ms control tick: read AVP hand tracking, retarget (``A3UTeleop``), send the joint targets
to the backend, ``backend.advance()``. Before that, the scene is placed in the AVP world from the
user's pose (``SceneAligner``) and shown in the headset.

Safety-relevant behaviour:
* While ``backend.ready()`` is false nothing is sent and the teleop is kept synced to the measured
  joints, so it starts from where the robot is once it becomes ready (then countdown + ramp).
* Keys (terminal, or the MuJoCo viewer): Space pause/resume, Backspace reset, q quit, plus
  backend-specific keys (the real robot adds ``e`` = software e-stop).
"""

from __future__ import annotations

import argparse
import os
import queue
import select
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import mujoco
import numpy as np

from agibot_teleop import a3u
from agibot_teleop.backend import RobotBackend
from agibot_teleop.human import parse_tracking
from agibot_teleop.retarget.arm import ArmIKConfig
from agibot_teleop.teleop import A3UTeleop, SceneAligner, State, TeleopConfig, pose, rot_z, yaw_placement

CONTROL_DT = 0.01  # 100 Hz
MAX_LAG = 0.05     # [s] if the loop falls further behind the wall clock, skip ahead instead of lagging
VIEW_DT = 1 / 60
STREAM_HZ = 90     # pose stream to the AVP (its display rate); the scene changes at 100 Hz anyway
KEY_SPACE, KEY_BACKSPACE, KEY_Q = 32, 259, ord("q")


def add_teleop_args(parser: argparse.ArgumentParser, max_joint_vel: float) -> None:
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
    parser.add_argument("--max-joint-vel", type=float, default=max_joint_vel, help="arm joint speed limit [rad/s]")
    parser.add_argument("--viewer", action=argparse.BooleanOptionalAction, default=None,
                        help="local MuJoCo viewer on this machine (default: on without --ip, off with --ip)")
    parser.add_argument("--duration", type=float, default=None, help="stop after this many seconds")


@dataclass
class RunOptions:
    ip: str | None = None
    port: int = 50051
    place: tuple[float, float, float, float] | None = None
    place_height: str = "floor"
    mapping: str | None = None
    no_ar: bool = False
    scale: float = 1.0
    countdown: float = 3.0
    smoothing: float = 0.2
    max_joint_vel: float = 2.0
    viewer: bool | None = None
    duration: float | None = None
    extra_keys: dict[int, Callable[[], None]] = field(default_factory=dict)  # key code -> action

    @classmethod
    def from_args(cls, args: argparse.Namespace, **extra) -> "RunOptions":
        names = cls.__dataclass_fields__.keys() - {"extra_keys"}
        return cls(**{n: getattr(args, n) for n in names if hasattr(args, n)}, **extra)


class TerminalKeys:
    """Single key presses from the terminal (no Enter needed), if stdin is a terminal."""

    _MAP = {" ": KEY_SPACE, "\x7f": KEY_BACKSPACE, "\x08": KEY_BACKSPACE}

    def __init__(self):
        self.queue: queue.Queue[int] = queue.Queue()
        self._old = None
        self._stop = threading.Event()
        if not sys.stdin.isatty():
            return
        import termios
        import tty

        fd = sys.stdin.fileno()
        self._old = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        threading.Thread(target=self._read, args=(fd,), daemon=True).start()

    def _read(self, fd: int) -> None:
        while not self._stop.is_set():
            if select.select([fd], [], [], 0.1)[0]:
                ch = os.read(fd, 1).decode(errors="ignore")
                if ch:
                    self.queue.put(self._MAP.get(ch, ord(ch.lower())))

    def close(self) -> None:
        self._stop.set()
        if self._old is not None:
            import termios

            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old)
            self._old = None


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


def run_teleop(backend: RobotBackend, opt: RunOptions) -> None:
    show_ar = opt.ip is not None and not opt.no_ar
    auto_place = opt.place is None and (show_ar or opt.ip is None)  # synthetic mode exercises it too
    mapping = opt.mapping or ("absolute" if auto_place else "relative")
    if mapping == "absolute" and not auto_place and opt.place is None:
        raise SystemExit("--mapping absolute needs the scene placement (automatic or --place)")
    teleop = A3UTeleop(backend.xml_path, TeleopConfig(
        position_scale=opt.scale,
        engage_countdown=opt.countdown,
        smoothing=opt.smoothing,
        mapping=mapping,
        arm=ArmIKConfig(max_joint_velocity=opt.max_joint_vel),
    ))
    show_viewer = opt.viewer if opt.viewer is not None else opt.ip is None

    def sync_teleop():
        teleop.reset({s: backend.arm_positions(s) for s in a3u.SIDES},
                     {s: backend.hand_positions(s) for s in a3u.SIDES})

    sync_teleop()

    streamer = synthetic = None
    if opt.ip:
        from avp_stream import VisionProStreamer

        streamer = VisionProStreamer(ip=opt.ip, record=False)
        read_frame = lambda t: parse_tracking(streamer.get_latest())
    else:
        from agibot_teleop.synthetic import SyntheticHuman

        # a user standing somewhere in the room, facing +y (like the AVP's start direction)
        synthetic = SyntheticHuman(backend.display_model, yaw_deg=90.0, start_delay=opt.countdown + 3.0,
                                   origin=(0.4, -0.3, 0.0))
        read_frame = synthetic.frame
        print("No --ip: using synthetic hands")

    # Scene placement in the AVP world (robot frame -> AVP world).
    world_from_robot = None
    if opt.place is not None:
        x, y, z, yaw = opt.place
        world_from_robot = pose(rot_z(np.radians(yaw)), np.array([x, y, z]))
    elif auto_place:
        print("Hold both hands in front of you (forearms forward, palms facing each other) and keep still ...")
        aligner = SceneAligner({s: teleop.arm_ik.palm_pose(s) for s in a3u.SIDES},
                               floor_z=0.0 if opt.place_height == "floor" else None)
        t0 = time.perf_counter()
        while world_from_robot is None:
            t = time.perf_counter() - t0
            world_from_robot = aligner.update(read_frame(t), t)
            time.sleep(0.01)
        print("Scene placed at [x y z yaw] = [{:.2f} {:.2f} {:.2f} {:.0f}]".format(*yaw_placement(world_from_robot)))
    if world_from_robot is not None:
        teleop.set_world_from_robot(world_from_robot)
    if show_ar:
        streamer.configure_mujoco(xml_path=str(backend.xml_path), model=backend.display_model,
                                  data=backend.display_data,
                                  relative_to=yaw_placement(world_from_robot) if world_from_robot is not None else None,
                                  grpc_port=opt.port, streaming_hz=STREAM_HZ)
        # configure_mujoco() silently switches hand tracking to the scene ("sim") frame, i.e. it
        # pre-applies inv(world_from_robot). The teleop applies that itself, so keep tracking in
        # the AVP world frame or the targets get rotated by the placement yaw twice.
        streamer.set_origin("avp")
        streamer.start_webrtc()

    terminal = TerminalKeys()
    viewer = None
    if show_viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(backend.display_model, backend.display_data,
                                              key_callback=terminal.queue.put)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = backend.display_model.camera("overview").id

    extra = "".join(f", {chr(k)}: {fn.__doc__ or fn.__name__}" for k, fn in opt.extra_keys.items())
    print(f"Hold both hands in front of you (palms facing each other). Space: pause/resume, q / Ctrl+C: quit{extra}")
    t_ctrl = 0.0  # control clock
    start = time.perf_counter()
    last_view, last_state, last_count, last_reason = 0.0, None, None, None
    cmd = None
    skipped, last_skip_report = 0.0, 0.0
    # [s] time spent per section since the last lag report, to see where a slow loop goes
    timing = dict.fromkeys(("tracking", "teleop", "robot", "stream"), 0.0)
    ticks = 0
    frame = None
    try:
        while viewer is None or viewer.is_running():
            wall = time.perf_counter() - start
            if opt.duration is not None and wall > opt.duration:
                break
            quit_ = False
            while not terminal.queue.empty():
                key = terminal.queue.get()
                if ord("A") <= key <= ord("Z"):  # the MuJoCo viewer reports letters upper case
                    key += 32
                if key == KEY_SPACE:
                    teleop.toggle_pause()
                elif key == KEY_BACKSPACE:
                    if backend.reset():
                        sync_teleop()
                elif key == KEY_Q:
                    quit_ = True
                elif key in opt.extra_keys:
                    opt.extra_keys[key]()
            if quit_:
                break

            # Stay real time: never accumulate delay. If the loop fell behind (slow machine,
            # GC, window resize, ...), jump the clock instead of replaying old time.
            behind = wall - t_ctrl
            if behind > MAX_LAG:
                start += behind - CONTROL_DT
                wall = time.perf_counter() - start
                skipped += behind - CONTROL_DT
                if wall - last_skip_report > 2.0:
                    per_tick = ", ".join(f"{k} {1000 * v / max(ticks, 1):.1f}" for k, v in timing.items())
                    print(f"[warn] loop too slow, skipped {skipped * 1000:.0f} ms so far "
                          f"(ms per {CONTROL_DT * 1000:.0f} ms tick: {per_tick})")
                    timing = dict.fromkeys(timing, 0.0)
                    ticks = 0
                    last_skip_report = wall

            stepped = False
            if t_ctrl < wall and streamer is not None:  # a control tick is due
                t0 = time.perf_counter()
                frame = read_frame(t_ctrl)
                timing["tracking"] += time.perf_counter() - t0
            budget = 5
            while t_ctrl < wall and budget > 0:
                t0 = time.perf_counter()
                if synthetic is not None:
                    frame = read_frame(t_ctrl)
                ok, reason = backend.ready()
                if reason != last_reason:
                    print(f"[{t_ctrl:6.1f}s] robot {'ready' if ok else 'NOT ready: ' + reason}")
                    last_reason = reason
                if ok:
                    cmd = teleop.update(frame, t_ctrl, CONTROL_DT)
                else:
                    sync_teleop()  # follow the measured robot, send nothing
                    cmd = None
                t1 = time.perf_counter()
                if cmd is not None:
                    for s in a3u.SIDES:
                        backend.set_arm_targets(s, cmd.arm[s])
                        backend.set_hand_targets(s, cmd.hand[s])
                backend.advance(CONTROL_DT)
                timing["teleop"] += t1 - t0
                timing["robot"] += time.perf_counter() - t1
                t_ctrl += CONTROL_DT
                ticks += 1
                budget -= 1
                stepped = True

            if cmd is not None:
                if cmd.state != last_state:
                    print(f"[{t_ctrl:6.1f}s] {cmd.state.value}")
                    last_state = cmd.state
                if cmd.countdown is not None and int(np.ceil(cmd.countdown)) != last_count:
                    last_count = int(np.ceil(cmd.countdown))
                    print(f"          engaging in {last_count} ...")
            if viewer is not None and wall - last_view >= VIEW_DT:
                if cmd is not None:
                    draw_targets(viewer, cmd.palm_targets, cmd.state == State.ENGAGED)
                viewer.sync()
                last_view = wall
            if stepped and show_ar:
                # once per control tick: the poses only change when the scene is updated
                t0 = time.perf_counter()
                streamer.update_sim()
                timing["stream"] += time.perf_counter() - t0
            time.sleep(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        terminal.close()
        if viewer is not None:
            viewer.close()
        backend.close()
    print(f"Stopped after {t_ctrl:.1f}s of control, skipped {skipped * 1000:.0f} ms to stay real time")

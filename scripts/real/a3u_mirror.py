"""Bring-up step 2 (read only): show the robot's measured joints on the MuJoCo twin. Sends nothing.

    docker/run.sh scripts/real/a3u_mirror.py --viewer                 # local viewer (needs X11)
    docker/run.sh scripts/real/a3u_mirror.py --ip 10.194.4.42 --place 1.0 0 0 180   # in the AVP

Move the robot's arms / hands (AgiBot's app, or by hand in a compliant mode) and check that the
twin moves the same joints in the same direction. Wrong signs or swapped joints must be fixed
before anything is commanded.
"""

import argparse
import time

import numpy as np

from agibot_teleop.app import TerminalKeys
from agibot_teleop.real.o10hand import DEFAULT_CONFIG, O10HandMap
from agibot_teleop.real.ros2_backend import A3URos2Backend
from agibot_teleop.teleop import yaw_placement, pose, rot_z


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", default=None, help="Vision Pro IP: show the twin in the AVP")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--place", type=float, nargs=4, default=(1.0, 0.0, 0.0, 180.0), metavar=("X", "Y", "Z", "YAW_DEG"),
                        help="twin placement in the AVP frame (default: 1 m ahead, facing you)")
    parser.add_argument("--viewer", action="store_true", help="local MuJoCo viewer")
    parser.add_argument("--hand-map", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()

    backend = A3URos2Backend(hand_map=O10HandMap.load(args.hand_map), publish=False, require_motion=False)
    streamer = viewer = None
    if args.ip:
        from avp_stream import VisionProStreamer

        streamer = VisionProStreamer(ip=args.ip, record=False)
        x, y, z, yaw = args.place
        streamer.configure_mujoco(xml_path=str(backend.xml_path), model=backend.display_model, data=backend.display_data,
                                  relative_to=yaw_placement(pose(rot_z(np.radians(yaw)), np.array([x, y, z]))),
                                  grpc_port=args.port, streaming_hz=60)
        streamer.start_webrtc()
    if args.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(backend.display_model, backend.display_data)
    keys = TerminalKeys()
    print("Mirroring the measured robot. q / Ctrl+C: quit")
    last_print = 0.0
    try:
        while (viewer is None or viewer.is_running()) and not (not keys.queue.empty() and keys.queue.get() == ord("q")):
            backend.advance(0.0)
            if viewer is not None:
                viewer.sync()
            if streamer is not None:
                streamer.update_sim()
            if time.monotonic() - last_print > 1.0:
                ok, why = backend.ready()
                print(f"left arm {np.round(backend.arm_positions('left'), 2)}  "
                      f"right arm {np.round(backend.arm_positions('right'), 2)}  {'' if ok else why}")
                last_print = time.monotonic()
            time.sleep(1 / 60)
    except KeyboardInterrupt:
        pass
    finally:
        keys.close()
        if viewer is not None:
            viewer.close()
        backend.close()


if __name__ == "__main__":
    main()

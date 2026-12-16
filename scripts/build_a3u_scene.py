"""Regenerate assets/agibot_a3u/scene_teleop.xml (sim, with table) and scene_real.xml (twin of
the real robot, no table) from the official A3 Ultra MJCF.

    uv run scripts/build_a3u_scene.py
    uv run scripts/build_a3u_scene.py --unlock-waist --unlock-head
"""

import argparse

import mujoco

from agibot_teleop.sim.scene import SceneConfig, write_standard_scenes, write_teleop_scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None, help="write only this MJCF (default: both standard scenes)")
    parser.add_argument("--unlock-waist", action="store_true", help="keep the 3 waist joints actuated")
    parser.add_argument("--unlock-head", action="store_true", help="keep the 2 head joints actuated")
    parser.add_argument("--no-objects", action="store_true", help="table without the cube / bottle")
    parser.add_argument("--wrist-cameras", action="store_true", help="keep the official model's wrist cameras")
    args = parser.parse_args()

    cfg = SceneConfig(
        lock_waist=not args.unlock_waist,
        lock_head=not args.unlock_head,
        add_objects=not args.no_objects,
        wrist_cameras=args.wrist_cameras,
    )
    paths = [write_teleop_scene(args.out, cfg)] if args.out else write_standard_scenes(cfg)
    for path in paths:
        model = mujoco.MjModel.from_xml_path(str(path))
        print(f"Wrote {path}")
        print(f"  nq={model.nq} nv={model.nv} actuators={model.nu}")
    print("  actuated:", ", ".join(model.actuator(i).name for i in range(model.nu)))


if __name__ == "__main__":
    main()

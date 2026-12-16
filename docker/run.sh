#!/usr/bin/env bash
# Run something in the ROS 2 Jazzy container (podman or docker), with the repo mounted.
#
#   docker/run.sh scripts/real/a3u_probe.py               # real robot network settings
#   A3U_ENV=fake docker/run.sh -m agibot_teleop.real.fake_robot
#   A3U_ENV=fake docker/run.sh scripts/teleop_a3u_real.py --fake
#   docker/run.sh bash                                    # shell (ros2 topic list, ...)
#
# Environment: A3U_ENV=robot (default: config/a3u_robot.env) or fake (config/fake.env),
# CONTAINER_ENGINE=podman|docker, IMAGE=..., REBUILD=1 to rebuild the image,
# NAME=... to name the container (e.g. to stop a background fake robot: podman stop NAME).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENGINE=${CONTAINER_ENGINE:-$(command -v podman || command -v docker)}
IMAGE=${IMAGE:-agibot-teleop:jazzy}
ENV_FILE="$ROOT/config/${A3U_ENV:-a3u_robot}.env"
[[ "${A3U_ENV:-}" == "robot" ]] && ENV_FILE="$ROOT/config/a3u_robot.env"

if [[ -n "${REBUILD:-}" ]] || ! "$ENGINE" image inspect "$IMAGE" >/dev/null 2>&1; then
    "$ENGINE" build -t "$IMAGE" -f "$ROOT/docker/Dockerfile" "$ROOT"
fi

args=(run --rm --init --network host --ipc host --security-opt label=disable
      -v "$ROOT:/workspace" -w /workspace --env-file "$ENV_FILE" -e PYTHONUNBUFFERED=1)
[[ -t 0 && -t 1 ]] && args+=(-it)
[[ -n "${NAME:-}" ]] && args+=(--name "$NAME")
if [[ -n "${DISPLAY:-}" ]]; then  # MuJoCo viewer via X11 / Xwayland
    args+=(-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix)
    [[ -n "${XAUTHORITY:-}" && -f "$XAUTHORITY" ]] && args+=(-e XAUTHORITY=/tmp/.Xauthority -v "$XAUTHORITY:/tmp/.Xauthority:ro")
fi
# rootless podman maps the container's root to you; with docker run as your user so files
# written into the repo (logs/, config drafts) stay yours
[[ "$(basename "$ENGINE")" == docker ]] && args+=(--user "$(id -u):$(id -g)" -e HOME=/tmp)
exec "$ENGINE" "${args[@]}" "$IMAGE" "$@"

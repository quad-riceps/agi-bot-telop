#!/usr/bin/env bash
# Source ROS 2 and the venv (deps baked into the image, project from the mounted repo), then run:
#   <script>.py args...   -> python script
#   -m module args...     -> python -m module
#   anything else         -> that command (bash, ros2 topic list, pytest, ...)
set -eo pipefail
source /opt/ros/jazzy/setup.bash
source /opt/venv/bin/activate
cd /workspace
if [[ "${1:-}" == *.py || "${1:-}" == "-m" ]]; then
    exec python "$@"
fi
exec "$@"

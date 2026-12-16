# ROS 2 Jazzy (Ubuntu 24.04, Python 3.12) + this project, to run the real-robot teleop.
# Build / run with docker/run.sh (it builds the image on first use).
FROM docker.io/library/ros:jazzy-ros-base

# MuJoCo viewer (GLFW / OpenGL over X11), ffmpeg for av / pydub
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-venv libgl1 libegl1 libglfw3 libxrandr2 libxinerama1 libxcursor1 libxi6 ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

# The venv sees the system site-packages so rclpy / sensor_msgs (from apt) are importable.
# It lives outside the repo mount so it never collides with the host's .venv.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_CACHE_DIR=/tmp/uv-cache
RUN uv venv --system-site-packages --python /usr/bin/python3 /opt/venv

# Dependencies only; the project itself comes from the mounted repo via PYTHONPATH (no network
# needed at run time - rebuild with REBUILD=1 docker/run.sh ... when the dependencies change).
WORKDIR /workspace
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --extra usd --extra diffik --no-install-project \
    && rm -rf /tmp/uv-cache && chmod -R a+rwX /opt/venv  # run.sh may run as the host user

ENV PYTHONPATH=/workspace/src
COPY docker/entrypoint.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]

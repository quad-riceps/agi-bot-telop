#!/usr/bin/env bash
# Fetch the reference examples + MuJoCo/Isaac demo assets from Improbable-AI/VisionProTeleop.
# They are not part of this repo (~120 MB); the examples expect the assets at ../assets.
set -euo pipefail

REPO_URL="https://github.com/Improbable-AI/VisionProTeleop.git"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

git clone --depth 1 "$REPO_URL" "$TMP/VisionProTeleop"
SRC="$TMP/VisionProTeleop"

rm -rf "$ROOT/examples" "$ROOT/assets/mujoco_demos" "$ROOT/assets/isaac_demos"
cp -r "$SRC/examples" "$ROOT/examples"
mkdir -p "$ROOT/assets"
cp -r "$SRC/assets/mujoco_demos" "$SRC/assets/isaac_demos" "$ROOT/assets/"
cp "$SRC/LICENSE" "$ROOT/LICENSE-VisionProTeleop"
find "$ROOT/examples" "$ROOT/assets" -name .DS_Store -delete

echo "Fetched upstream examples at commit $(git -C "$SRC" rev-parse --short HEAD)"

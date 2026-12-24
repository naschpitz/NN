#!/usr/bin/env bash
#
# Build the NN monorepo from the repository root.
#
# Two build profiles keep dev iteration from clobbering a release executable that
# may be mid-training:
#   --development  (default)  ->  build-dev/  (CMAKE_BUILD_TYPE=Debug)
#   --release                 ->  build/      (CMAKE_BUILD_TYPE=Release)
#
# Qt6 kit:
#   --static  (default)   use the "static" configure preset
#   --shared              use the "shared" configure preset
#
# The presets live in the git-ignored root CMakeUserPresets.json. If that file
# is absent, CMake uses the Qt6 found on its default search paths (for example
# a distro/Homebrew Qt6); passing --static/--shared explicitly requires the file.
#
# Use --only to build one component plus its dependencies:
#   ./build.sh --release --only NN-CLI     # ANN, CNN and NN-CLI
#   ./build.sh --release --only NN-Server  # ANN, CNN and NN-Server
#   Supported components: ANN, CNN, NN-CLI, NN-Server
#
# Usage:
#   ./build.sh                       # dev (Debug), all components, static Qt6
#   ./build.sh --release             # release (Release), all components, static Qt6
#   ./build.sh --development --shared
#   ./build.sh --release --shared
#   ./build.sh --release --only NN-CLI
#   ./build.sh --help
#
# Outputs live under the repo root: build/ (Release) and build-dev/ (Debug).
#

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE="development"
KIT="static"
KIT_EXPLICIT=0
ONLY=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --development) MODE="development" ;;
    --release)     MODE="release" ;;
    --static)      KIT="static"; KIT_EXPLICIT=1 ;;
    --shared)      KIT="shared"; KIT_EXPLICIT=1 ;;
    --only)
      if [[ $# -lt 2 ]]; then
        echo "error: --only requires a component (ANN, CNN, NN-CLI or NN-Server)" >&2
        exit 1
      fi
      ONLY="$2"
      shift
      ;;
    -h|--help)
      sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "error: unknown argument '$1'" >&2
      echo "       expected --development|--release|--static|--shared|--only <component>" >&2
      exit 1
      ;;
  esac
  shift
done

if [[ "$MODE" == "development" ]]; then
  BUILD_DIR="build-dev"
  BUILD_TYPE="Debug"
else
  BUILD_DIR="build"
  BUILD_TYPE="Release"
fi

case "$ONLY" in
  "")
    TOGGLES=(-DBUILD_ANN=ON -DBUILD_CNN=ON -DBUILD_NN_CLI=ON -DBUILD_NN_SERVER=ON)
    ;;
  ANN)
    TOGGLES=(-DBUILD_ANN=ON -DBUILD_CNN=OFF -DBUILD_NN_CLI=OFF -DBUILD_NN_SERVER=OFF)
    ;;
  CNN)
    TOGGLES=(-DBUILD_ANN=ON -DBUILD_CNN=ON -DBUILD_NN_CLI=OFF -DBUILD_NN_SERVER=OFF)
    ;;
  NN-CLI)
    TOGGLES=(-DBUILD_ANN=ON -DBUILD_CNN=ON -DBUILD_NN_CLI=ON -DBUILD_NN_SERVER=OFF)
    ;;
  NN-Server)
    TOGGLES=(-DBUILD_ANN=ON -DBUILD_CNN=ON -DBUILD_NN_CLI=OFF -DBUILD_NN_SERVER=ON)
    ;;
  *)
    echo "error: unknown component '$ONLY' (expected ANN, CNN, NN-CLI or NN-Server)" >&2
    exit 1
    ;;
esac

PRESET_FILE="$ROOT/CMakeUserPresets.json"
if [[ -f "$PRESET_FILE" ]]; then
  USE_PRESET=1
  QT_LABEL="kit=$KIT"
elif [[ "$KIT_EXPLICIT" -eq 1 ]]; then
  echo "error: --$KIT requires $PRESET_FILE" >&2
  echo "       create it with your Qt6 kit paths, or omit --static/--shared to use CMake's default Qt6 search paths" >&2
  exit 1
else
  USE_PRESET=0
  QT_LABEL="Qt6 from default search paths"
fi

echo "Building NN (${ONLY:-all components}) into $BUILD_DIR/ ($BUILD_TYPE, $QT_LABEL)..."

# Ensure the OpenCLWrapper submodules under each extern/ are present.
git -C "$ROOT" submodule update --init --recursive

jobs="$(nproc 2>/dev/null || echo 4)"

cd "$ROOT"
if [[ "$USE_PRESET" -eq 1 ]]; then
  cmake --preset "$KIT" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE="$BUILD_TYPE" "${TOGGLES[@]}"
else
  cmake -S "$ROOT" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE="$BUILD_TYPE" "${TOGGLES[@]}"
fi
cmake --build "$BUILD_DIR" -j"$jobs"

echo
echo "NN built into $BUILD_DIR/ (${ONLY:-all components}, $BUILD_TYPE, $QT_LABEL)"

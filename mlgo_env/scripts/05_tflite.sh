#!/usr/bin/env bash
# Step 5: build TFLite and its dependencies (required to compile LLVM in
# development mode), using the official ml-compiler-opt
# buildbot/build_tflite.sh; generates tflite.cmake under TFLITE_DIR for
# LLVM's cmake -C.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.env"

STEP=05_tflite
stamp_check $STEP && { echo "[$STEP] already done, skipping"; exit 0; }
log_step "Building the TFLite dependency"

BUILD_SCRIPT="$MLGO_SRC/buildbot/build_tflite.sh"
[ -f "$BUILD_SCRIPT" ] || { echo "Error: $BUILD_SCRIPT not found, run 03_sources.sh first"; exit 1; }

# cmake 4.x dropped compatibility with cmake_minimum_required < 3.5;
# some of TFLite's third-party deps are still old projects, so relax
# the policy version.
export CMAKE_POLICY_VERSION_MINIMUM=3.5

mkdir -p "$TFLITE_DIR"
cd "$TFLITE_DIR"
bash "$BUILD_SCRIPT"

[ -f "$TFLITE_DIR/tflite.cmake" ] || { echo "Error: tflite.cmake was not generated"; exit 1; }

stamp_done $STEP
echo "[$STEP] done, generated $TFLITE_DIR/tflite.cmake"

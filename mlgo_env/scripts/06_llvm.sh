#!/usr/bin/env bash
# Step 6: build LLVM/clang in MLGO development mode (TFLite support).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.env"

STEP=06_llvm
stamp_check $STEP && { echo "[$STEP] already done, skipping"; exit 0; }
log_step "Configuring and building LLVM ($LLVM_VERSION, TFLite development mode)"

[ -f "$TFLITE_DIR/tflite.cmake" ] || { echo "Error: tflite.cmake missing, run 05_tflite.sh first"; exit 1; }

export CMAKE_POLICY_VERSION_MINIMUM=3.5

cmake -G Ninja -S "$LLVM_SRC/llvm" -B "$LLVM_BUILD" \
  -C "$TFLITE_DIR/tflite.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_PROJECTS="clang" \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_TARGETS_TO_BUILD="$LLVM_TARGETS" \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF \
  -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_PARALLEL_COMPILE_JOBS="$JOBS" \
  -DLLVM_PARALLEL_LINK_JOBS="$LINK_JOBS"

# Confirm TFLite is enabled
grep -q 'LLVM_HAVE_TFLITE:BOOL=ON\|TFLITE' "$LLVM_BUILD/CMakeCache.txt" \
  || { echo "Error: CMake configuration did not enable TFLite"; exit 1; }

# Run ninja under nice so the system stays responsive during the build
nice -n 10 ninja -C "$LLVM_BUILD" -j "$JOBS" \
  clang opt llc llvm-link llvm-dis llvm-as llvm-ar llvm-nm llvm-objcopy llvm-size llvm-readobj

stamp_done $STEP
echo "[$STEP] done, artifacts in $LLVM_BUILD/bin"

#!/usr/bin/env bash
# Step 3: fetch sources: llvm-project (pinned release tag, shallow clone)
# and ml-compiler-opt.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.env"

STEP=03_sources
stamp_check $STEP && { echo "[$STEP] already done, skipping"; exit 0; }
log_step "Cloning sources"

mkdir -p "$THIRD_PARTY"

if [ ! -d "$LLVM_SRC/.git" ]; then
  echo "Cloning llvm-project @ $LLVM_VERSION (shallow) ..."
  git clone --depth 1 --branch "$LLVM_VERSION" \
    https://github.com/llvm/llvm-project.git "$LLVM_SRC"
else
  echo "llvm-project already present, skipping clone"
fi

if [ ! -d "$MLGO_SRC/.git" ]; then
  echo "Cloning ml-compiler-opt ..."
  git clone --depth 1 https://github.com/google/ml-compiler-opt.git "$MLGO_SRC"
else
  echo "ml-compiler-opt already present, skipping clone"
fi

echo "Pinned versions:"
git -C "$LLVM_SRC" log -1 --format='  llvm-project     %h (%s)'
git -C "$MLGO_SRC" log -1 --format='  ml-compiler-opt  %h (%s)'

stamp_done $STEP
echo "[$STEP] done"

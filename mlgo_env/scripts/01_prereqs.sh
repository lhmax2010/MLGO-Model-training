#!/usr/bin/env bash
# Step 1: check/install system dependencies. No sudo needed when everything
# is already present.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.env"

STEP=01_prereqs
stamp_check $STEP && { echo "[$STEP] already done, skipping"; exit 0; }
log_step "Checking system dependencies"

REQUIRED_CMDS=(git curl cmake ninja g++ make ar)
APT_PKGS=(git curl cmake ninja-build build-essential zlib1g-dev libxml2-dev)

missing=()
for c in "${REQUIRED_CMDS[@]}"; do
  command -v "$c" >/dev/null 2>&1 || missing+=("$c")
done
[ -f /usr/include/zlib.h ] || missing+=(zlib1g-dev)

if [ ${#missing[@]} -eq 0 ]; then
  echo "All system dependencies present; no apt install needed."
else
  echo "Missing: ${missing[*]} — installing via apt (requires sudo)..."
  sudo apt-get update
  sudo apt-get install -y "${APT_PKGS[@]}"
fi

# cmake version check (LLVM 22 requires >= 3.20)
cmake_ver=$(cmake --version | head -1 | grep -oE '[0-9]+\.[0-9]+' | head -1)
awk -v v="$cmake_ver" 'BEGIN { split(v,a,"."); exit !(a[1]>3 || (a[1]==3 && a[2]>=20)) }' \
  || { echo "Error: cmake $cmake_ver is too old, need >= 3.20"; exit 1; }

echo "Toolchain versions:"
cmake --version | head -1
ninja --version
g++ --version | head -1

stamp_done $STEP
echo "[$STEP] done"

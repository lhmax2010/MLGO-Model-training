#!/usr/bin/env bash
# Step 2: download miniconda into a repo-local directory and create the
# mlgo virtual environment (keeps the system Python untouched).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.env"

STEP=02_conda
stamp_check $STEP && { echo "[$STEP] already done, skipping"; exit 0; }
log_step "Installing miniconda and creating the $CONDA_ENV_NAME env (python $PYTHON_VERSION)"

CONDA="$MINICONDA_DIR/bin/conda"

if [ ! -x "$CONDA" ]; then
  installer="$BUILD_DIR/miniconda-installer.sh"
  mkdir -p "$BUILD_DIR"
  echo "Downloading miniconda ..."
  curl -fL --retry 3 -o "$installer" \
    "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
  bash "$installer" -b -p "$MINICONDA_DIR"
  rm -f "$installer"
fi

# Newer conda requires accepting the default-channel ToS
# (older versions lack the subcommand; failure is harmless).
"$CONDA" tos accept --override-channels \
  --channel https://repo.anaconda.com/pkgs/main \
  --channel https://repo.anaconda.com/pkgs/r 2>/dev/null || true

if [ ! -x "$CONDA_ENV_DIR/bin/python" ]; then
  "$CONDA" create -y -n "$CONDA_ENV_NAME" "python=$PYTHON_VERSION"
fi

"$CONDA_ENV_DIR/bin/python" --version

stamp_done $STEP
echo "[$STEP] done"

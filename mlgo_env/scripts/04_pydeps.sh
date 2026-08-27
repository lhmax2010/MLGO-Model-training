#!/usr/bin/env bash
# Step 4: install the Python training dependencies into the mlgo conda env.
# Prefers the official ml-compiler-opt Pipfile.lock.<py-version> (reproducible);
# falls back to the package list from the official demo docs if lock
# conversion fails.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.env"

STEP=04_pydeps
stamp_check $STEP && { echo "[$STEP] already done, skipping"; exit 0; }
log_step "Installing Python training dependencies"

PY="$CONDA_ENV_DIR/bin/python"
[ -x "$PY" ] || { echo "Error: conda env missing, run 02_conda.sh first"; exit 1; }

"$PY" -m pip install --upgrade pip

LOCK="$MLGO_SRC/Pipfile.lock.$PYTHON_VERSION"
REQ="$BUILD_DIR/mlgo-requirements.txt"
mkdir -p "$BUILD_DIR"

if [ -f "$LOCK" ]; then
  echo "Generating requirements from official $(basename "$LOCK") ..."
  "$PY" -m pip install pipenv
  cp -f "$LOCK" "$MLGO_SRC/Pipfile.lock"
  if (cd "$MLGO_SRC" && "$CONDA_ENV_DIR/bin/pipenv" requirements > "$REQ"); then
    "$PY" -m pip install -r "$REQ"
  else
    echo "Warning: pipenv export failed, falling back to the demo package list"
    "$PY" -m pip install tensorflow-cpu gin-config cloudpickle psutil tf_agents absl-py
  fi
else
  echo "$LOCK not found, installing the demo package list ..."
  "$PY" -m pip install tensorflow-cpu gin-config cloudpickle psutil tf_agents absl-py
fi

# mlgo-utils: corpus tooling shipped with LLVM (extract_ir /
# combine_training_corpus / make_corpus). In LLVM 22 the mlgo-utils
# directory also contains the non-package IR2Vec dir, which breaks
# setuptools auto-discovery ("Multiple top-level packages"), so install
# from a copy with an explicit packages declaration appended.
if [ -d "$LLVM_SRC/llvm/utils/mlgo-utils" ]; then
  pkg_copy="$BUILD_DIR/mlgo-utils-pkg"
  rm -rf "$pkg_copy"
  cp -r "$LLVM_SRC/llvm/utils/mlgo-utils" "$pkg_copy"
  if ! grep -q '\[tool\.setuptools\.packages' "$pkg_copy/pyproject.toml"; then
    printf '\n[tool.setuptools.packages.find]\ninclude = ["mlgo*"]\n' >> "$pkg_copy/pyproject.toml"
  fi
  "$PY" -m pip install "$pkg_copy"
fi

stamp_done $STEP
echo "[$STEP] done"

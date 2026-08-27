#!/usr/bin/env bash
# Step 7: verify environment integrity (always re-runnable, no stamp).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.env"

log_step "Verifying the MLGO training environment"
PY="$CONDA_ENV_DIR/bin/python"
fail=0

check() {
  local desc="$1"; shift
  if "$@" >/dev/null 2>&1; then
    echo "  [OK]   $desc"
  else
    echo "  [FAIL] $desc"
    fail=1
  fi
}

# 1. clang works and has TFLite
check "clang runs"                        "$LLVM_BUILD/bin/clang" --version
check "LLVM built with TFLite enabled"    grep -rq '#define LLVM_HAVE_TFLITE' \
                                            "$LLVM_BUILD/include/llvm/Config/"
check "clang compiles a C program"        bash -c "echo 'int main(){return 0;}' | \
                                            '$LLVM_BUILD/bin/clang' -O2 -x c - -c -o /dev/null"
check "opt exposes ml-inliner flags"      bash -c "'$LLVM_BUILD/bin/opt' --help-hidden | grep -q enable-ml-inliner"

# 2. Python training side
check "conda env python works"            "$PY" --version
check "tensorflow imports"                "$PY" -c "import tensorflow"
check "tf_agents imports"                 "$PY" -c "import tf_agents"
check "gin-config imports"                "$PY" -c "import gin"
check "compiler_opt framework imports"    env PYTHONPATH="$MLGO_SRC" "$PY" -c "import compiler_opt.rl.trainer"

if [ $fail -eq 0 ]; then
  echo -e "\nAll checks passed. Activate with: source $ROOT_DIR/activate.sh"
else
  echo -e "\nSome checks failed; see the logs under logs/."
  exit 1
fi

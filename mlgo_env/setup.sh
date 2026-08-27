#!/usr/bin/env bash
# =============================================================
# MLGO training environment - one-shot setup entry point
# Usage: bash setup.sh
# Each step drops a stamp on completion; re-running skips finished
# steps automatically. To force-rerun a step, delete
# .stamps/<step>.done and run again.
# =============================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/config.env"

mkdir -p "$LOG_DIR"
MAIN_LOG="$LOG_DIR/setup_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$MAIN_LOG") 2>&1

echo "MLGO training environment setup started: $(date)"
echo "LLVM: $LLVM_VERSION | Python: $PYTHON_VERSION | jobs: $JOBS (link: $LINK_JOBS)"
echo "Log: $MAIN_LOG"

STEPS=(
  01_prereqs
  02_conda
  03_sources
  04_pydeps
  05_tflite
  06_llvm
  07_verify
)

for s in "${STEPS[@]}"; do
  bash "$ROOT/scripts/$s.sh"
done

echo -e "\nMLGO training environment setup finished: $(date)"
echo "Activate with: source $ROOT/activate.sh"

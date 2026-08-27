#!/usr/bin/env bash
# Entry point: runs the pipeline under the mlgo conda environment.
# Usage examples:
#   ./run.sh all                          # full pipeline, default config
#   ./run.sh -c my.toml all               # custom config
#   ./run.sh trace --force                # re-run one stage
#   ./run.sh status
#   nohup ./run.sh all > train.out 2>&1 & # long runs
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MLGO_ENV_ROOT="${MLGO_ENV_ROOT:-/home/toolchain/Desktop/mlgo_env}"

PY="$MLGO_ENV_ROOT/toolchain/miniconda3/envs/mlgo/bin/python"
if [ ! -x "$PY" ]; then
    echo "error: mlgo conda env python not found at $PY" >&2
    echo "       set MLGO_ENV_ROOT or run mlgo_env/setup.sh first" >&2
    exit 2
fi

cd "$ROOT"
exec "$PY" -m pipeline "$@"

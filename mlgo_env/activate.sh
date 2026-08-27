# Source this file to enter the MLGO training environment
# (conda env + freshly built clang toolchain).
# Usage: source activate.sh
_MLGO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_MLGO_ROOT/config.env"

source "$MINICONDA_DIR/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_NAME"

export PATH="$LLVM_BUILD/bin:$PATH"
export PYTHONPATH="$MLGO_SRC${PYTHONPATH:+:$PYTHONPATH}"
export LLVM_INSTALL_DIR="$LLVM_BUILD"

echo "MLGO environment activated:"
echo "  clang            : $(command -v clang)"
echo "  python           : $(command -v python)"
echo "  training framework: $MLGO_SRC (added to PYTHONPATH)"

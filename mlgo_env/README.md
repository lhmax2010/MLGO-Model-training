# mlgo-env

Automated scripts for a one-shot setup of an [MLGO](https://github.com/google/ml-compiler-opt) (Machine Learning Guided Optimization for LLVM) **training environment**.

The repository contains only scripts and configuration; large files such as the LLVM sources, miniconda, and build artifacts are downloaded/generated at run time and excluded via `.gitignore`, so the repo itself never carries any large files.

## What gets set up

- A standalone miniconda environment (Python 3.11, system Python untouched) with the training dependencies (TensorFlow / tf-agents, versions pinned by the official ml-compiler-opt `Pipfile.lock.3.11`)
- `llvm-project @ llvmorg-22.1.8` sources, with clang / opt / llc built in MLGO development mode (TFLite support)
- The `google/ml-compiler-opt` training framework (corpus extraction, RL training scripts)
- `mlgo-utils` (corpus tooling shipped with LLVM)

## Usage

### Native (Ubuntu 22.04 / 24.04)

```bash
bash setup.sh          # one-shot setup, full logs under logs/
source activate.sh     # enter the environment once setup finishes
```

- No sudo is needed when the system toolchain (cmake/ninja/g++ etc.) is already present; missing packages are installed via `apt`.
- Resumable: each step drops a marker in `.stamps/` on completion, so re-running `setup.sh` after an interruption skips finished steps. To force-rerun a step, delete the matching `.stamps/<step>.done`.
- Versions, paths, and parallelism are centralized in `config.env`.

### Docker

```bash
docker build -t mlgo-env -f docker/Dockerfile .
docker run -it mlgo-env
```

## Layout

```
config.env        global configuration (LLVM version, paths, parallelism)
setup.sh          one-shot entry point
activate.sh       source to enter the env (conda env + clang PATH + PYTHONPATH)
scripts/
  01_prereqs.sh   system dependency check/install
  02_conda.sh     miniconda + mlgo virtual environment
  03_sources.sh   clone llvm-project / ml-compiler-opt
  04_pydeps.sh    Python training dependencies
  05_tflite.sh    build TFLite (required for development mode)
  06_llvm.sh      build LLVM/clang
  07_verify.sh    environment verification
docker/Dockerfile containerized equivalent of the same flow
```

## Resource requirements

Roughly 30 GB of disk and 16 GB+ of RAM; a full run takes about an hour on a 20-core machine (most of it in the LLVM build). Build parallelism defaults to a conservative 40% of cores with link jobs capped at 2 to avoid OOM; tune `JOBS` / `LINK_JOBS` in `config.env` for beefier machines.

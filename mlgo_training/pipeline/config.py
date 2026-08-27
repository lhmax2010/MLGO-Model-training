"""Configuration loading and validation.

Config files may be TOML (with comments, recommended for humans) or JSON
(convenient for programmatic callers, e.g. a tuning agent). Every tunable
lives here; the pipeline code contains no hard-coded hyperparameters.
"""

import copy
import json
import os
import sys
import tomllib
from pathlib import Path


class ConfigError(Exception):
    pass


# Full default configuration. A user config only needs to override what
# differs; dicts are merged recursively.
DEFAULTS = {
    "env": {
        # Root of the mlgo_env checkout; clang/llvm-size/llvm-objcopy and the
        # ml-compiler-opt sources are derived from it. Each derived path can
        # be overridden individually below.
        "mlgo_env_root": os.environ.get("MLGO_ENV_ROOT",
                                        str(Path.home() / "Desktop/mlgo_env")),
        "clang_path": "",
        "llvm_size_path": "",
        "llvm_objcopy_path": "",
        "mlgo_src": "",
    },
    "workspace": {
        # All artifacts, state and run records live under this directory.
        "root": "workspace",
    },
    "problem": {
        # Only "inlining" is implemented; the knob exists so regalloc etc. can
        # be added without changing the interface.
        "type": "inlining",
    },
    "input": {
        # "build":  user provides a compile_commands.json whose objects embed
        #           bitcode (-Xclang -fembed-bitcode=all); stage 'extract'
        #           runs extract_ir to produce the corpus.
        # "corpus": user provides a ready-made corpus directory; 'extract' is
        #           skipped.
        "mode": "build",
        "compile_commands": "",
        "obj_base_dir": "",
        "corpus_dir": "",
    },
    "extract": {
        "cmd_filter": "^-Oz$",
        "thinlto_build": "",       # "", "distributed" or "local"
        "num_workers": 0,          # 0 = tool default (all cores)
    },
    "validate": {
        "min_modules": 20,
    },
    "trace": {
        "sampling_rate": 1.0,
        "num_workers": 0,
    },
    "vocab": {
        "enabled": True,
        "sampling_fraction": 1.0,  # lower to reduce memory footprint
        "parallelism": 0,
        "num_buckets": 1000,
    },
    "warmstart": {                 # behavioral cloning (train_bc.py)
        "num_iterations": 100000,
        "batch_size": 64,
        "learning_rate": 0.001,
        "extra_gin_bindings": [],  # raw gin bindings, agent escape hatch
    },
    "train": {                     # PPO RL training (train_locally.py)
        "num_policy_iterations": 3000,
        "num_iterations": 300,
        "batch_size": 256,
        "train_sequence_length": 16,
        "num_modules": 100,
        "learning_rate": 0.00003,
        "moving_average_decay_rate": 0.8,
        "num_workers": 0,
        "extra_gin_bindings": [],
    },
    "evaluate": {
        "sampling_rate": 1.0,
        "num_workers": 0,
    },
}


def _merge(base: dict, override: dict, path="") -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k not in base:
            raise ConfigError(f"unknown config key: {path}{k}")
        if isinstance(base[k], dict):
            if not isinstance(v, dict):
                raise ConfigError(f"config key {path}{k} must be a table/object")
            out[k] = _merge(base[k], v, f"{path}{k}.")
        else:
            out[k] = v
    return out


class Config:
    """Resolved configuration with derived absolute paths."""

    def __init__(self, raw: dict, config_path: Path | None):
        self.raw = raw
        self.config_path = config_path
        env = raw["env"]
        root = Path(env["mlgo_env_root"]).expanduser()
        llvm_bin = root / "build/llvm/bin"
        self.clang = Path(env["clang_path"] or llvm_bin / "clang")
        self.llvm_size = Path(env["llvm_size_path"] or llvm_bin / "llvm-size")
        self.llvm_objcopy = Path(env["llvm_objcopy_path"] or llvm_bin / "llvm-objcopy")
        self.mlgo_src = Path(env["mlgo_src"] or root / "third_party/ml-compiler-opt")
        # extract_ir is a console script installed next to the running python
        self.extract_ir = Path(sys.executable).parent / "extract_ir"

        ws = Path(raw["workspace"]["root"]).expanduser()
        if not ws.is_absolute():
            base = config_path.parent if config_path else Path.cwd()
            ws = (base / ws).resolve()
        self.workspace_root = ws

    def __getitem__(self, section: str) -> dict:
        return self.raw[section]

    # -- gin helpers ------------------------------------------------------
    @property
    def gin_dir(self) -> Path:
        return self.mlgo_src / "compiler_opt/rl/inlining/gin_configs"

    def validate(self):
        if self.raw["problem"]["type"] != "inlining":
            raise ConfigError("only problem.type='inlining' is supported in v1")
        mode = self.raw["input"]["mode"]
        if mode not in ("build", "corpus"):
            raise ConfigError("input.mode must be 'build' or 'corpus'")
        if mode == "build" and not self.raw["input"]["compile_commands"]:
            raise ConfigError("input.mode='build' requires input.compile_commands")
        if mode == "corpus" and not self.raw["input"]["corpus_dir"]:
            raise ConfigError("input.mode='corpus' requires input.corpus_dir")
        for p, what in [(self.clang, "clang"), (self.llvm_size, "llvm-size"),
                        (self.mlgo_src, "ml-compiler-opt sources")]:
            if not p.exists():
                raise ConfigError(f"{what} not found at {p} "
                                  "(check env.mlgo_env_root / overrides)")
        if mode == "build":
            if not self.llvm_objcopy.exists():
                raise ConfigError(f"llvm-objcopy not found at {self.llvm_objcopy}")
            if not self.extract_ir.exists():
                raise ConfigError(
                    f"extract_ir not found at {self.extract_ir}; run under the "
                    "mlgo conda env (use run.sh) or pip install mlgo-utils")
            cc = Path(self.raw["input"]["compile_commands"]).expanduser()
            if not cc.exists():
                raise ConfigError(f"compile_commands not found: {cc}")
        else:
            cd = Path(self.raw["input"]["corpus_dir"]).expanduser()
            if not cd.is_dir():
                raise ConfigError(f"corpus_dir not found: {cd}")

    def corpus_dir(self, workspace) -> Path:
        """Where the corpus lives, depending on input mode."""
        if self.raw["input"]["mode"] == "corpus":
            return Path(self.raw["input"]["corpus_dir"]).expanduser().resolve()
        return workspace.artifact("extract")


def load_config(path: str | None) -> Config:
    if path is None:
        # default: config/default.toml next to the package root
        path = Path(__file__).resolve().parent.parent / "config/default.toml"
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    if path.suffix == ".toml":
        with open(path, "rb") as f:
            user = tomllib.load(f)
    elif path.suffix == ".json":
        with open(path) as f:
            user = json.load(f)
    else:
        raise ConfigError("config must be .toml or .json")
    cfg = Config(_merge(DEFAULTS, user), path)
    cfg.validate()
    return cfg

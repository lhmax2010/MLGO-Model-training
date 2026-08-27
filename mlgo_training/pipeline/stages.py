"""Stage definitions, fingerprint-based invalidation, and the executor.

Each stage declares:
  params(cfg, ws)  - everything that affects its OUTPUT (hyperparameters,
                     input file hashes, tool identities). Pure-speed knobs
                     (num_workers/parallelism) are deliberately excluded.
  run(cfg, ws, ctx) - execute the stage, raising on failure.

A stage's fingerprint = hash(params + upstream stage's fingerprint), so any
config or input change automatically invalidates the stage and everything
downstream, while unrelated changes (e.g. only training hyperparameters)
let corpus/trace/vocab be reused as-is.
"""

import json
import shutil
import subprocess
import os
import sys
import time
from pathlib import Path

from .config import Config
from .state import Workspace, RunContext
from .util import (AbortedByWatchdog, StageFailure, file_identity, now_iso,
                   run_logged, sha256_file, sha256_of)

STAGE_ORDER = ["extract", "validate", "trace", "vocab",
               "warmstart", "train", "evaluate"]

# stage -> exit code on failure (documented in README)
EXIT_CODES = {s: 11 + i for i, s in enumerate(STAGE_ORDER)}


def qstr(v) -> str:
    """Quote a value as a python string literal for a gin binding."""
    return f"'{v}'"


def active_stages(cfg: Config) -> list[str]:
    stages = list(STAGE_ORDER)
    if cfg["input"]["mode"] == "corpus":
        stages.remove("extract")
    if not cfg["vocab"]["enabled"]:
        stages.remove("vocab")
    return stages


def _corpus_identity(corpus_dir: Path) -> str:
    desc = corpus_dir / "corpus_description.json"
    return sha256_file(desc) if desc.exists() else "missing"


def _tool_env(cfg: Config) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cfg.mlgo_src) + (
        ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PATH"] = str(cfg.clang.parent) + ":" + env["PATH"]
    return env


def _wipe(d: Path):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)


def _trace_file(ws: Workspace) -> Path:
    return ws.artifact("trace") / "default_trace"


# --------------------------------------------------------------------------
# params: what goes into each stage's fingerprint
# --------------------------------------------------------------------------

def stage_params(stage: str, cfg: Config, ws: Workspace) -> dict:
    c = cfg.raw
    if stage == "extract":
        cc = Path(c["input"]["compile_commands"]).expanduser()
        return {
            "compile_commands": sha256_file(cc),
            "cmd_filter": c["extract"]["cmd_filter"],
            "thinlto_build": c["extract"]["thinlto_build"],
            "obj_base_dir": c["input"]["obj_base_dir"],
            "objcopy": file_identity(cfg.llvm_objcopy),
        }
    if stage == "validate":
        corpus = cfg.corpus_dir(ws)
        return {
            "corpus_dir": str(corpus),
            "corpus_content": _corpus_identity(corpus),
            "min_modules": c["validate"]["min_modules"],
        }
    if stage == "trace":
        return {
            "sampling_rate": c["trace"]["sampling_rate"],
            "clang": file_identity(cfg.clang),
            "llvm_size": file_identity(cfg.llvm_size),
        }
    if stage == "vocab":
        return {
            "sampling_fraction": c["vocab"]["sampling_fraction"],
            "num_buckets": c["vocab"]["num_buckets"],
        }
    if stage == "warmstart":
        return {
            "num_iterations": c["warmstart"]["num_iterations"],
            "batch_size": c["warmstart"]["batch_size"],
            "learning_rate": c["warmstart"]["learning_rate"],
            "extra_gin_bindings": c["warmstart"]["extra_gin_bindings"],
            "vocab_enabled": c["vocab"]["enabled"],
        }
    if stage == "train":
        keys = ["num_policy_iterations", "num_iterations", "batch_size",
                "train_sequence_length", "num_modules", "learning_rate",
                "moving_average_decay_rate", "extra_gin_bindings"]
        p = {k: c["train"][k] for k in keys}
        p["clang"] = file_identity(cfg.clang)
        p["vocab_enabled"] = c["vocab"]["enabled"]
        return p
    if stage == "evaluate":
        return {"sampling_rate": c["evaluate"]["sampling_rate"]}
    raise ValueError(f"unknown stage {stage}")


# --------------------------------------------------------------------------
# stage implementations
# --------------------------------------------------------------------------

def _vocab_binding(cfg: Config, ws: Workspace) -> list[str]:
    """Point training at the generated vocab (or keep the repo default)."""
    if not cfg["vocab"]["enabled"]:
        return []
    return ["--gin_bindings=inlining.config.get_observation_processing_layer_"
            f"creator.quantile_file_dir={qstr(ws.artifact('vocab'))}"]


def run_extract(cfg: Config, ws: Workspace, ctx: RunContext) -> dict:
    out = ws.artifact("extract")
    _wipe(out)
    c = cfg.raw
    cmd = [cfg.extract_ir,
           "--input", Path(c["input"]["compile_commands"]).expanduser(),
           "--input_type", "json",
           "--output_dir", out,
           "--llvm_objcopy_path", cfg.llvm_objcopy]
    if c["extract"]["cmd_filter"]:
        cmd += ["--cmd_filter", c["extract"]["cmd_filter"]]
    if c["extract"]["thinlto_build"]:
        cmd += ["--thinlto_build", c["extract"]["thinlto_build"]]
    if c["input"]["obj_base_dir"]:
        cmd += ["--obj_base_dir", Path(c["input"]["obj_base_dir"]).expanduser()]
    if c["extract"]["num_workers"] > 0:
        cmd += ["--num_workers", c["extract"]["num_workers"]]
    run_logged(cmd, ctx.log_path("extract"), cwd=cfg.mlgo_src, env=_tool_env(cfg))
    return {"corpus_dir": str(out)}


def run_validate(cfg: Config, ws: Workspace, ctx: RunContext) -> dict:
    corpus = cfg.corpus_dir(ws)
    desc_path = corpus / "corpus_description.json"
    log = ctx.log_path("validate")
    problems = []
    info = {"corpus_dir": str(corpus)}
    if not desc_path.exists():
        problems.append(f"corpus_description.json missing in {corpus} - "
                        "was the corpus produced by extract_ir?")
    else:
        with open(desc_path) as f:
            desc = json.load(f)
        modules = desc.get("modules", [])
        info["modules"] = len(modules)
        info["has_thinlto"] = desc.get("has_thinlto", False)
        info["corpus_hash"] = sha256_file(desc_path)
        min_mod = cfg["validate"]["min_modules"]
        if len(modules) < min_mod:
            problems.append(
                f"corpus has only {len(modules)} modules "
                f"(validate.min_modules={min_mod}); training on a tiny corpus "
                "gives poor policies. Check extract.cmd_filter (did it filter "
                "out everything?) and whether the build embedded bitcode "
                "(-Xclang -fembed-bitcode=all).")
        # spot-check that module files actually exist
        for m in modules[:5]:
            bc = corpus / (m + ".bc")
            if not bc.exists():
                problems.append(f"module file missing: {bc}")
                break
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        f.write(f"# validate @ {now_iso()}\n")
        f.write(json.dumps(info, indent=2) + "\n")
        for p in problems:
            f.write(f"PROBLEM: {p}\n")
    if problems:
        for p in problems:
            print(f"[validate] PROBLEM: {p}")
        raise StageFailure("validate", 1, log)
    print(f"[validate] corpus OK: {info.get('modules')} modules at {corpus}")
    return info


def run_trace(cfg: Config, ws: Workspace, ctx: RunContext) -> dict:
    out_dir = ws.artifact("trace")
    _wipe(out_dir)
    c = cfg.raw
    cmd = [sys.executable, "compiler_opt/tools/generate_default_trace.py",
           "--data_path", cfg.corpus_dir(ws),
           "--output_path", _trace_file(ws),
           "--gin_files=compiler_opt/rl/inlining/gin_configs/common.gin",
           f"--gin_bindings=clang_path={qstr(cfg.clang)}",
           f"--gin_bindings=llvm_size_path={qstr(cfg.llvm_size)}",
           "--sampling_rate", c["trace"]["sampling_rate"]]
    if c["trace"]["num_workers"] > 0:
        cmd += ["--num_workers", c["trace"]["num_workers"]]
    run_logged(cmd, ctx.log_path("trace"), cwd=cfg.mlgo_src, env=_tool_env(cfg))
    if not _trace_file(ws).exists():
        raise StageFailure("trace", 1, ctx.log_path("trace"))
    return {"trace_file": str(_trace_file(ws))}


def run_vocab(cfg: Config, ws: Workspace, ctx: RunContext) -> dict:
    out_dir = ws.artifact("vocab")
    _wipe(out_dir)
    c = cfg.raw
    cmd = [sys.executable, "compiler_opt/tools/generate_vocab.py",
           "--input", _trace_file(ws),
           "--output_dir", out_dir,
           "--gin_files=compiler_opt/rl/inlining/gin_configs/common.gin",
           "--sampling_fraction", c["vocab"]["sampling_fraction"],
           "--num_buckets", c["vocab"]["num_buckets"]]
    if c["vocab"]["parallelism"] > 0:
        cmd += ["--parallelism", c["vocab"]["parallelism"]]
    run_logged(cmd, ctx.log_path("vocab"), cwd=cfg.mlgo_src, env=_tool_env(cfg))
    n_files = len(list(out_dir.glob("*")))
    if n_files == 0:
        raise StageFailure("vocab", 1, ctx.log_path("vocab"))
    return {"vocab_dir": str(out_dir), "files": n_files}


def run_warmstart(cfg: Config, ws: Workspace, ctx: RunContext) -> dict:
    out_dir = ws.artifact("warmstart")
    _wipe(out_dir)
    c = cfg.raw["warmstart"]
    cmd = [sys.executable, "compiler_opt/rl/train_bc.py",
           "--root_dir", out_dir,
           "--data_path", _trace_file(ws),
           "--gin_files=compiler_opt/rl/inlining/gin_configs/"
           "behavioral_cloning_nn_agent.gin",
           f"--gin_bindings=train_eval.num_iterations={c['num_iterations']}",
           f"--gin_bindings=train_eval.batch_size={c['batch_size']}",
           f"--gin_bindings=tf.train.AdamOptimizer.learning_rate={c['learning_rate']}"]
    cmd += _vocab_binding(cfg, ws)
    cmd += [f"--gin_bindings={b}" for b in c["extra_gin_bindings"]]
    run_logged(cmd, ctx.log_path("warmstart"), cwd=cfg.mlgo_src,
               env=_tool_env(cfg))
    policy = out_dir / "saved_policy"
    if not policy.exists():
        raise StageFailure("warmstart", 1, ctx.log_path("warmstart"))
    return {"warmstart_policy": str(policy)}


def run_train(cfg: Config, ws: Workspace, ctx: RunContext,
              resume: bool = False) -> dict:
    out_dir = ws.artifact("train")
    if not resume:
        _wipe(out_dir)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
    c = cfg.raw["train"]
    warmstart_policy = ws.artifact("warmstart") / "saved_policy"
    cmd = [sys.executable, "compiler_opt/rl/train_locally.py",
           "--root_dir", out_dir,
           "--data_path", cfg.corpus_dir(ws),
           "--gin_files=compiler_opt/rl/inlining/gin_configs/ppo_nn_agent.gin",
           f"--gin_bindings=clang_path={qstr(cfg.clang)}",
           f"--gin_bindings=llvm_size_path={qstr(cfg.llvm_size)}",
           f"--gin_bindings=train_eval.warmstart_policy_dir={qstr(warmstart_policy)}",
           f"--gin_bindings=train_eval.num_policy_iterations={c['num_policy_iterations']}",
           f"--gin_bindings=train_eval.num_iterations={c['num_iterations']}",
           f"--gin_bindings=train_eval.batch_size={c['batch_size']}",
           f"--gin_bindings=train_eval.train_sequence_length={c['train_sequence_length']}",
           f"--gin_bindings=train_eval.num_modules={c['num_modules']}",
           f"--gin_bindings=train_eval.moving_average_decay_rate={c['moving_average_decay_rate']}",
           f"--gin_bindings=tf.train.AdamOptimizer.learning_rate={c['learning_rate']}"]
    cmd += _vocab_binding(cfg, ws)
    cmd += [f"--gin_bindings={b}" for b in c["extra_gin_bindings"]]
    if c["num_workers"] > 0:
        cmd += ["--num_workers", c["num_workers"]]

    # train_locally.py loops forever if the collected data never fills a
    # batch (trainer only warns, global_step stays 0). Abort after repeated
    # occurrences instead of burning hours silently.
    skip_marker = "skip training because do not have enough data"
    skips = 0

    def stall_watchdog(line: str):
        nonlocal skips
        if skip_marker in line:
            skips += 1
            if skips >= 10:
                return ("training makes no progress: batch never filled "
                        f"({skips} consecutive '{skip_marker}' warnings). "
                        "Reduce train.batch_size / train.train_sequence_length "
                        "or enlarge the corpus / train.num_modules.")
        return None

    try:
        run_logged(cmd, ctx.log_path("train"), cwd=cfg.mlgo_src,
                   env=_tool_env(cfg), abort_check=stall_watchdog)
    except AbortedByWatchdog as e:
        print(f"[train] ABORTED: {e}", file=sys.stderr)
        raise StageFailure("train", 1, ctx.log_path("train"))
    policy = out_dir / "saved_policy"
    if not policy.exists():
        raise StageFailure("train", 1, ctx.log_path("train"))
    return {"saved_policy": str(policy), "resumed": resume}


def run_evaluate(cfg: Config, ws: Workspace, ctx: RunContext) -> dict:
    from . import metrics as metrics_mod
    out_dir = ws.artifact("evaluate")
    _wipe(out_dir)
    c = cfg.raw
    report = out_dir / "performance_report.csv"
    cmd = [sys.executable, "compiler_opt/tools/generate_default_trace.py",
           "--data_path", cfg.corpus_dir(ws),
           "--policy_path", ws.artifact("train") / "saved_policy",
           "--output_performance_path", report,
           "--gin_files=compiler_opt/rl/inlining/gin_configs/common.gin",
           f"--gin_bindings=clang_path={qstr(cfg.clang)}",
           f"--gin_bindings=llvm_size_path={qstr(cfg.llvm_size)}",
           "--sampling_rate", c["evaluate"]["sampling_rate"]]
    if c["evaluate"]["num_workers"] > 0:
        cmd += ["--num_workers", c["evaluate"]["num_workers"]]
    run_logged(cmd, ctx.log_path("evaluate"), cwd=cfg.mlgo_src,
               env=_tool_env(cfg))
    if not report.exists():
        raise StageFailure("evaluate", 1, ctx.log_path("evaluate"))
    result = {
        "performance_report": str(report),
        "size": metrics_mod.parse_performance_csv(report),
        "training_rewards": metrics_mod.parse_tb_rewards(ws.artifact("train")),
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


RUNNERS = {
    "extract": run_extract,
    "validate": run_validate,
    "trace": run_trace,
    "vocab": run_vocab,
    "warmstart": run_warmstart,
    "train": run_train,
    "evaluate": run_evaluate,
}


# --------------------------------------------------------------------------
# executor
# --------------------------------------------------------------------------

def _fingerprint(stage: str, cfg: Config, ws: Workspace,
                 upstream_fp: str | None) -> str:
    return sha256_of({"stage": stage,
                      "params": stage_params(stage, cfg, ws),
                      "upstream": upstream_fp})


def _needed(stage: str, fp: str, ws: Workspace) -> tuple[bool, str]:
    st = ws.stage_state(stage)
    if st is None:
        return True, "no previous run"
    if st["status"] != "done":
        return True, f"previous status: {st['status']}"
    if st["fingerprint"] != fp:
        return True, "config or inputs changed"
    if stage in ("extract", "trace", "vocab", "warmstart", "train", "evaluate"):
        art = ws.artifact(stage)
        if not art.exists() or not any(art.iterdir()):
            return True, "artifact missing"
    return False, "up-to-date"


def execute(cfg: Config, ws: Workspace, target: str, force: bool = False,
            resume: bool = False) -> RunContext:
    """Run all active stages up to and including `target`.

    Stages whose fingerprints match their recorded state are skipped.
    `force` re-runs the target stage (or every stage when target='all').
    `resume` continues PPO training from existing checkpoints instead of
    wiping the model directory.
    """
    order = active_stages(cfg)
    if target == "all":
        to_run = order
    else:
        if target not in order:
            raise SystemExit(
                f"stage '{target}' is not active with the current config "
                f"(active: {', '.join(order)})")
        to_run = order[:order.index(target) + 1]

    ctx = RunContext(ws, target, cfg.raw)
    upstream_fp = None
    metrics = None
    try:
        for stage in to_run:
            fp = _fingerprint(stage, cfg, ws, upstream_fp)
            is_explicit = force and (target == "all" or stage == target)
            needed, reason = _needed(stage, fp, ws)
            if not needed and not is_explicit:
                print(f"[{stage}] skipped ({reason})")
                ctx.record(stage, status="skipped", reason=reason,
                           fingerprint=fp)
                upstream_fp = fp
                continue
            why = "forced" if (is_explicit and not needed) else reason
            print(f"\n===== [{now_iso()}] stage: {stage} ({why}) =====")
            ws.invalidate_from(stage, order)
            ctx.record(stage, status="running", reason=why, fingerprint=fp,
                       started_at=now_iso())
            t0 = time.time()
            try:
                if stage == "train":
                    info = RUNNERS[stage](cfg, ws, ctx, resume=resume)
                else:
                    info = RUNNERS[stage](cfg, ws, ctx)
            except subprocess.CalledProcessError as e:
                raise StageFailure(stage, e.returncode, ctx.log_path(stage))
            duration = time.time() - t0
            ws.record_stage(stage, fp, "done", info)
            ctx.record(stage, status="done", duration_sec=round(duration, 1),
                       info=info)
            if stage == "evaluate":
                metrics = info
            upstream_fp = fp
        ctx.finish(success=True, metrics=metrics)
        return ctx
    except StageFailure as e:
        ctx.record(e.stage, status="failed", returncode=e.returncode,
                   log=str(e.log_path))
        ctx.finish(success=False)
        print(f"\nFAILED: {e}", file=sys.stderr)
        raise SystemExit(EXIT_CODES[e.stage])

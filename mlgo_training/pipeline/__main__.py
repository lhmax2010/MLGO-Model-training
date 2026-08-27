"""CLI entry point.

Usage:
  python -m pipeline [--config CFG] <command> [--force] [--resume]

Commands: all | extract | validate | trace | vocab | warmstart | train |
          evaluate | status

Exit codes: 0 ok, 2 config error, 11..17 = the failing stage
(extract=11, validate=12, trace=13, vocab=14, warmstart=15, train=16,
 evaluate=17).
"""

import argparse
import json
import sys

from .config import ConfigError, load_config
from .stages import STAGE_ORDER, active_stages, execute
from .state import Workspace


def cmd_status(cfg, ws: Workspace):
    order = active_stages(cfg)
    print(f"workspace : {ws.root}")
    print(f"config    : {cfg.config_path}")
    print(f"input mode: {cfg['input']['mode']}  "
          f"(corpus: {cfg.corpus_dir(ws)})")
    print(f"\n{'stage':<10} {'status':<10} {'completed at':<20} info")
    for stage in order:
        st = ws.stage_state(stage)
        if st is None:
            print(f"{stage:<10} {'-':<10}")
            continue
        info = st.get("info") or {}
        brief = {k: v for k, v in info.items()
                 if not isinstance(v, (dict, list))}
        print(f"{stage:<10} {st['status']:<10} {st['completed_at']:<20} "
              f"{json.dumps(brief) if brief else ''}")
    metrics = (ws.artifact("evaluate") / "metrics.json")
    if metrics.exists():
        print(f"\nlatest metrics: {metrics}")
        with open(metrics) as f:
            m = json.load(f)
        size = m.get("size", {})
        red = size.get("size_reduction")
        if red is not None:
            print(f"  size reduction vs heuristic: {red:.2%}  "
                  f"(improved {size.get('modules_improved')}/"
                  f"{size.get('modules_evaluated')} modules)")
    latest = ws.runs / "latest"
    if latest.exists():
        print(f"latest run    : {latest.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        prog="python -m pipeline",
        description="Automated MLGO inlining-for-size training pipeline")
    parser.add_argument("--config", "-c", default=None,
                        help="config file (.toml or .json); "
                             "default: config/default.toml")
    parser.add_argument("command", choices=["all", *STAGE_ORDER, "status"])
    parser.add_argument("--force", action="store_true",
                        help="re-run the named stage (or all stages for "
                             "'all') even if up-to-date")
    parser.add_argument("--resume", action="store_true",
                        help="for 'train'/'all': continue PPO training from "
                             "existing checkpoints instead of starting fresh")
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        sys.exit(2)

    ws = Workspace(cfg.workspace_root)
    if args.command == "status":
        cmd_status(cfg, ws)
        return

    ctx = execute(cfg, ws, args.command, force=args.force, resume=args.resume)
    print(f"\nOK. results: {ctx.dir / 'results.json'}")
    if ctx.results.get("metrics"):
        size = ctx.results["metrics"].get("size", {})
        red = size.get("size_reduction")
        if red is not None:
            print(f"size reduction vs heuristic: {red:.2%}  "
                  f"(improved {size.get('modules_improved')}/"
                  f"{size.get('modules_evaluated')} modules)")


if __name__ == "__main__":
    main()

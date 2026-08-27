"""Workspace layout, persistent stage state, and per-run records.

Layout:
  <workspace>/
    artifacts/<stage>/     stage outputs (corpus, trace, vocab, warmstart,
                           model, evaluate)
    state.json             per-stage fingerprint + status (drives invalidation)
    runs/<run_id>/         per-invocation: config snapshot, logs, results.json
    runs/latest            symlink to the most recent run
"""

import json
import os
from pathlib import Path

from .util import now_iso

# Artifact directory names per stage ('validate' has no artifact of its own).
ARTIFACT_NAMES = {
    "extract": "corpus",
    "trace": "trace",
    "vocab": "vocab",
    "warmstart": "warmstart",
    "train": "model",
    "evaluate": "evaluate",
}


class Workspace:
    def __init__(self, root: Path):
        self.root = root
        self.artifacts = root / "artifacts"
        self.runs = root / "runs"
        self.state_path = root / "state.json"
        for d in (self.artifacts, self.runs):
            d.mkdir(parents=True, exist_ok=True)
        self.state = self._load_state()

    def _load_state(self) -> dict:
        if self.state_path.exists():
            with open(self.state_path) as f:
                return json.load(f)
        return {"stages": {}}

    def save_state(self):
        tmp = self.state_path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=2)
        os.replace(tmp, self.state_path)

    def artifact(self, stage: str) -> Path:
        return self.artifacts / ARTIFACT_NAMES[stage]

    def stage_state(self, stage: str) -> dict | None:
        return self.state["stages"].get(stage)

    def record_stage(self, stage: str, fingerprint: str, status: str,
                     info: dict | None = None):
        self.state["stages"][stage] = {
            "fingerprint": fingerprint,
            "status": status,
            "completed_at": now_iso(),
            "artifact": str(self.artifact(stage)) if stage in ARTIFACT_NAMES else None,
            "info": info or {},
        }
        self.save_state()

    def invalidate_from(self, stage: str, order: list[str]):
        """Drop recorded state for `stage` and everything after it."""
        if stage not in order:
            return
        for s in order[order.index(stage):]:
            self.state["stages"].pop(s, None)
        self.save_state()


class RunContext:
    """One pipeline invocation: logs, config snapshot, results.json."""

    def __init__(self, workspace: Workspace, command: str, config_raw: dict):
        run_id = now_iso().replace(":", "-") + "_" + command
        self.dir = workspace.runs / run_id
        self.dir.mkdir(parents=True)
        self.results = {
            "run_id": run_id,
            "command": command,
            "started_at": now_iso(),
            "finished_at": None,
            "success": None,
            "stages": {},
            "metrics": None,
        }
        with open(self.dir / "config_snapshot.json", "w") as f:
            json.dump(config_raw, f, indent=2)
        latest = workspace.runs / "latest"
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(self.dir.name)

    def log_path(self, stage: str) -> Path:
        return self.dir / f"{stage}.log"

    def record(self, stage: str, **fields):
        self.results["stages"].setdefault(stage, {}).update(fields)
        self.save()

    def finish(self, success: bool, metrics: dict | None = None):
        self.results["finished_at"] = now_iso()
        self.results["success"] = success
        if metrics is not None:
            self.results["metrics"] = metrics
        self.save()

    def save(self):
        with open(self.dir / "results.json", "w") as f:
            json.dump(self.results, f, indent=2)

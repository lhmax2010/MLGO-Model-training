"""Metrics extraction: evaluate CSV report + TensorBoard reward summaries.

Everything is emitted as plain JSON so a human, a script, or a tuning agent
can consume training outcomes without scraping logs.
"""

import csv
import math
from pathlib import Path


def parse_performance_csv(path: Path) -> dict:
    """Parse generate_default_trace.py --output_performance_path output.

    Rows: module_name,key,default_reward,policy_reward
    For inlining-for-size, rewards are native size (smaller is better).
    """
    modules = 0
    total_default = 0.0
    total_policy = 0.0
    wins = losses = ties = 0
    log_ratio_sum = 0.0
    log_ratio_n = 0
    with open(path) as f:
        for row in csv.reader(f):
            if len(row) < 4:
                continue
            _, _, default_s, policy_s = row[0], row[1], row[2], row[3]
            try:
                d, p = float(default_s), float(policy_s)
            except ValueError:
                continue
            modules += 1
            total_default += d
            total_policy += p
            if p < d:
                wins += 1
            elif p > d:
                losses += 1
            else:
                ties += 1
            if d > 0 and p > 0:
                log_ratio_sum += math.log(p / d)
                log_ratio_n += 1
    reduction = ((total_default - total_policy) / total_default
                 if total_default > 0 else None)
    geomean_ratio = (math.exp(log_ratio_sum / log_ratio_n)
                     if log_ratio_n else None)
    return {
        "modules_evaluated": modules,
        "total_size_default": total_default,
        "total_size_policy": total_policy,
        # fraction of size saved vs heuristic; positive = policy is better
        "size_reduction": reduction,
        "geomean_size_ratio": geomean_ratio,   # <1 means policy smaller
        "modules_improved": wins,
        "modules_regressed": losses,
        "modules_unchanged": ties,
    }


def parse_tb_rewards(model_dir: Path, tail_n: int = 50) -> dict:
    """Extract reward-related scalars from TensorBoard event files.

    Returns {tag: {last, mean_tail, count, last_step}} for tags containing
    'reward'. Best-effort: returns an 'error' entry if TF parsing fails.
    """
    try:
        import tensorflow as tf
        from tensorflow.core.util import event_pb2
    except ImportError as e:
        return {"error": f"tensorflow unavailable: {e}"}

    series: dict[str, list[tuple[int, float]]] = {}
    event_files = sorted(model_dir.rglob("events.out.tfevents.*"))
    for ef in event_files:
        try:
            for rec in tf.compat.v1.io.tf_record_iterator(str(ef)):
                ev = event_pb2.Event.FromString(rec)
                if not ev.HasField("summary"):
                    continue
                for v in ev.summary.value:
                    if "reward" not in v.tag.lower():
                        continue
                    val = None
                    if v.HasField("simple_value"):
                        val = v.simple_value
                    elif v.HasField("tensor"):
                        try:
                            arr = tf.make_ndarray(v.tensor)
                            if arr.size == 1:
                                val = float(arr.reshape(-1)[0])
                        except Exception:
                            pass
                    if val is not None and math.isfinite(val):
                        series.setdefault(v.tag, []).append((ev.step, val))
        except Exception as e:
            series.setdefault("_parse_errors", []).append((0, 0.0))
    out = {}
    for tag, points in series.items():
        if tag == "_parse_errors":
            continue
        points.sort(key=lambda x: x[0])
        vals = [p[1] for p in points]
        tail = vals[-tail_n:]
        out[tag] = {
            "last": vals[-1],
            "mean_tail": sum(tail) / len(tail),
            "count": len(vals),
            "last_step": points[-1][0],
        }
    if not out:
        out["note"] = (f"no reward scalars found under {model_dir} "
                       f"({len(event_files)} event files scanned)")
    return out

"""Automated MLGO training pipeline (inlining, -Oz).

Stages: extract -> validate -> trace -> vocab -> warmstart -> train -> evaluate
Config-driven, fingerprint-based stage invalidation, machine-readable results.
"""

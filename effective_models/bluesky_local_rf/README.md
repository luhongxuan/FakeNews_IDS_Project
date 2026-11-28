# Bluesky local ranking RF

This package implements the fixed exploratory study B definition in `analysis/20261127_bluesky_local_model_build/PLAN.md`. It uses the shared `triage_pipeline.core` cleaning, snapshot and feature functions. Targets and eligibility use raw replies, including self replies, as required by the plan.

From the repository root, run `venv\Scripts\python.exe -m effective_models.bluesky_local_rf.tests.test_model` for unit checks. The package's `training.run_smoke` and `training.run_full` entry points run the shared loader, feature, fitting, leakage, roundtrip and privacy steps without importing research reference code. Their models always have `evaluation_status: not_evaluated`.

For reference-gated artifacts, run `venv\Scripts\python.exe analysis\20261127_bluesky_local_model_build\reproduce.py` for smoke; set `BLUESKY_LOCAL_MODE=full` for full. This analysis entry point imports the package and runs gates 1, 2 and 4 using the frozen research code. Only after gate 4 passes can T10 and T30 bundles carry `evaluation_status: reproduced_exploratory_study`. **The system should use only these reference-gated full artifacts after independent review**, never a smoke or package-only full artifact. Full execution is subject to the ten-minute estimate from the reference smoke run. No output is new validation evidence.

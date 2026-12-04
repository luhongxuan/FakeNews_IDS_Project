from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PLAN = ROOT / "analysis/20261127_bluesky_local_model_build/PLAN.md"
HASHES = PLAN.parent / "INPUT_HASHES.json"
RUN_NAMES = ("20261109_093759_full", "20261109_163551_full")
RUNS = ROOT / "analysis/bluesky_cascade_collection/runs"
FEATURE_NAMES = ("n_other", "n_self", "uniq_other", "max_depth", "mean_depth",
                 "first_other_s", "n_other_last5", "text_chars")
CUTOFFS = (10, 20, 30, 40, 50, 60)
SEEDS = (20261110, 20261111, 20261112)
HORIZON_SECONDS = 259200
DEVELOPMENT_END = "2026-10-28"
EXPECTED_COUNTS = {10: 3748, 20: 4187, 30: 4403, 40: 4539, 50: 4640, 60: 4718}
RF_PARAMS = {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 20, "n_jobs": 1}
TARGET_DEFINITION = "log1p(count of raw replies with T*60 < offset <= 259200; includes self; no parent chain)"

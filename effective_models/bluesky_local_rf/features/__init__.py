"""Cutoff feature conversion through the shared core."""
from datetime import datetime

from triage_pipeline import core
from effective_models.bluesky_local_rf.config import FEATURE_NAMES, HORIZON_SECONDS


def candidate(replies: list[list], cutoff_seconds: int) -> bool:
    return any(r[0] is not None and 0 <= r[0] <= cutoff_seconds for r in replies)


def future_count(replies: list[list], cutoff_seconds: int) -> int:
    return sum(r[0] is not None and cutoff_seconds < r[0] <= HORIZON_SECONDS for r in replies)


def vector(row: dict, cutoff_minutes: int) -> tuple[float, ...]:
    # IDs exist only in memory; index mapping preserves the original reply order.
    created = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))
    root = core.Thread("root", created, row["author_hash"], row["text_chars"],
                       "root", created, None)
    replies = [core.Reply("root", f"r{i}", "root" if r[2] == -1 else f"r{r[2]}",
                          r[3], r[0]) for i, r in enumerate(row["replies"])]
    clean, _ = core.basic_clean(root, replies)
    observed, _ = core.snapshot(root, clean, cutoff_minutes * 60)
    values = core.features(root, observed, cutoff_minutes * 60)
    return tuple(values[name] for name in FEATURE_NAMES)

"""Optional boundary between backend startup and the local Bluesky model."""
from __future__ import annotations

import sys
from pathlib import Path

from app.services import intervention_policy

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from effective_models.bluesky_local_rf import live as _live
except ImportError:
    _live = None
    print("[bluesky local model] runtime unavailable", flush=True)


if _live is None:
    class LocalModelError(RuntimeError):
        """Local model import failed before any request was served."""
else:
    LocalModelError = _live.LocalModelError


def checkpoint_for_elapsed(elapsed_seconds: float) -> int | None:
    """Use the policy's fixed checkpoint grid even when model imports fail."""
    usable = [minutes for minutes in intervention_policy.CHECKPOINTS_MINUTES
              if minutes * 60 <= elapsed_seconds]
    return max(usable) if usable else None


def load_model(cutoff_minutes: int):
    if _live is None:
        raise LocalModelError("LocalModelRuntimeUnavailable")
    return _live.load_model(cutoff_minutes)


def score_thread(thread_json: dict, root_created_at, cutoff_minutes: int) -> dict:
    if _live is None:
        raise LocalModelError("LocalModelRuntimeUnavailable")
    return _live.score_thread(thread_json, root_created_at, cutoff_minutes)

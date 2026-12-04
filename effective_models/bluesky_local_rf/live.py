"""Bluesky raw-thread adapter and validated local ranking inference."""
from __future__ import annotations

import hashlib
import json
import math
import platform
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import sklearn

from effective_models.bluesky_local_rf import config
from effective_models.bluesky_local_rf.features import candidate, vector

SCORER_ID = "bluesky_local_rf"
MANIFEST = config.HERE / "model_manifest.json"
ARTIFACTS = config.HERE / "artifacts"


class LocalModelError(RuntimeError):
    """A fixed, identifier-free model installation failure."""


def checkpoint_for_elapsed(elapsed_seconds: float) -> int | None:
    usable = [minutes for minutes in config.CUTOFFS if minutes * 60 <= elapsed_seconds]
    return max(usable) if usable else None


def _time(value) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else None
    if not isinstance(value, str):
        return None
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return result if result.tzinfo is not None else None
    except ValueError:
        return None


def live_features(thread_json: dict, root_created_at, cutoff_minutes: int) -> tuple[bool, tuple[float, ...] | None]:
    """Return only scoreability and numbers; author DIDs never leave this frame."""
    source = (thread_json.get("thread") or {}).get("post") or {}
    source_record = source.get("record") or {}
    start = _time(root_created_at)
    if start is None:
        raise ValueError("RootTimeMissingOrInvalid")
    replies: list[list] = []

    def walk(node: dict, parent_index: int, depth: int) -> None:
        for branch in node.get("replies") or []:
            post = branch.get("post")
            if not post:
                continue
            created = _time((post.get("record") or {}).get("createdAt"))
            offset = int((created - start).total_seconds()) if created else None
            replies.append([offset, depth, parent_index, (post.get("author") or {}).get("did") or ""])
            walk(branch, len(replies) - 1, depth + 1)

    walk(thread_json.get("thread") or {}, -1, 1)
    if not candidate(replies, cutoff_minutes * 60):
        return False, None
    row = {"created_at": start.isoformat(), "author_hash": (source.get("author") or {}).get("did") or "",
           "text_chars": len(source_record.get("text") or ""), "replies": replies}
    return True, vector(row, cutoff_minutes)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest() -> dict:
    if not MANIFEST.is_file():
        raise LocalModelError("LocalModelMissingManifest")
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (ValueError, OSError) as error:
        raise LocalModelError("LocalModelInvalidManifest") from error
    versions = manifest.get("versions", {})
    if versions.get("scikit_learn") != sklearn.__version__ or versions.get("numpy") != np.__version__:
        raise LocalModelError("LocalModelVersionMismatch")
    return manifest


@lru_cache(maxsize=6)
def _load_verified(path: str, digest: str):
    return joblib.load(path)


def load_model(cutoff_minutes: int) -> tuple[dict, str]:
    manifest = _manifest()
    entry = manifest.get("models", {}).get(str(cutoff_minutes))
    if entry is None:
        raise LocalModelError("LocalModelMissingCheckpoint")
    filename = entry.get("filename")
    if filename != f"bluesky_local_rf_T{cutoff_minutes}.joblib":
        raise LocalModelError("LocalModelInvalidManifest")
    path = ARTIFACTS / filename
    if not path.is_file():
        raise LocalModelError("LocalModelMissingFile")
    expected = entry.get("sha256")
    if _sha256(path) != expected:
        raise LocalModelError("LocalModelHashMismatch")
    try:
        bundle = _load_verified(str(path), expected)
    except Exception as error:
        raise LocalModelError("LocalModelLoadFailed") from error
    if tuple(bundle.get("feature_names", ())) != config.FEATURE_NAMES or bundle.get("cutoff_minutes") != cutoff_minutes:
        raise LocalModelError("LocalModelMetadataMismatch")
    if len(bundle.get("estimators", ())) != 3:
        raise LocalModelError("LocalModelEstimatorCountMismatch")
    if bundle.get("evaluation_status") != entry.get("evaluation_status") or bundle.get("versions", {}).get("scikit_learn") != manifest["versions"]["scikit_learn"] or bundle.get("versions", {}).get("numpy") != manifest["versions"]["numpy"]:
        raise LocalModelError("LocalModelMetadataMismatch")
    return bundle, expected


def score_thread(thread_json: dict, root_created_at, cutoff_minutes: int) -> dict:
    if cutoff_minutes not in config.CUTOFFS:
        raise ValueError("InvalidCheckpoint")
    scoreable, values = live_features(thread_json, root_created_at, cutoff_minutes)
    if not scoreable:
        return {"scoreable": False, "reason": "No observable reply at checkpoint"}
    bundle, digest = load_model(cutoff_minutes)
    x = np.asarray([values], dtype=float)
    mean_log1p = float(np.mean([model.predict(x)[0] for model in bundle["estimators"]]))
    ranking = max(math.expm1(mean_log1p), 0.0)
    if not math.isfinite(ranking):
        raise LocalModelError("LocalModelNonfiniteScore")
    return {"scoreable": True, "ranking_score": ranking, "scorer_id": SCORER_ID,
            "model_sha256": digest, "checkpoint_minutes": cutoff_minutes,
            "evaluation_status": bundle["evaluation_status"],
            "model_inputs": dict(zip(config.FEATURE_NAMES, values))}

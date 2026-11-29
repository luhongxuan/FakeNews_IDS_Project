"""Offline known-answer tests for the live adapter and verified loader."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import sklearn

from effective_models.bluesky_local_rf import live


class _Constant:
    def __init__(self, value):
        self.value = value

    def predict(self, x):
        return np.full(len(x), self.value)


def _tree():
    start = datetime(2026, 10, 20, tzinfo=timezone.utc)
    stamp = lambda seconds: (start + timedelta(seconds=seconds)).isoformat()
    def reply(seconds, author, children=None, *, timed=True):
        record = {"createdAt": stamp(seconds)} if timed else {}
        return {"post": {"record": record, "author": {"did": author}}, "replies": children or []}
    return start, {"thread": {"post": {"record": {"text": "12345"},
                                          "author": {"did": "ROOT_SECRET"}},
        "replies": [reply(-0.5, "ROOT_SECRET"), reply(-2, "OTHER_SECRET"),
                    reply(700, "OTHER_SECRET", [reply(100, "OTHER_SECRET")]),
                    {"replies": [reply(100, "OTHER_SECRET")]},
                    reply(600, "OTHER_SECRET"), reply(200, "", timed=False)]}}


class LiveAdapterTest(unittest.TestCase):
    def test_cutoff_boundaries_and_parent_chain(self):
        start, tree = _tree()
        scoreable, values = live.live_features(tree, start, 10)
        self.assertTrue(scoreable)
        # -0.5 truncates to zero and is a self reply; -2 is cleaned.
        # A child at 100 whose parent is at 700 is excluded.
        self.assertEqual((1., 1., 1., 1., 1., 600., 1., 5.), values)

    def test_no_observable_reply(self):
        start, tree = _tree()
        tree["thread"]["replies"] = [tree["thread"]["replies"][1]]
        self.assertEqual((False, None), live.live_features(tree, start, 10))

    def test_future_mutations_do_not_change_features_or_score(self):
        start, tree = _tree()
        bundle = {"estimators": [_Constant(1.), _Constant(2.), _Constant(3.)],
                  "evaluation_status": "not_evaluated"}
        with patch.object(live, "load_model", return_value=(bundle, "synthetic_hash")):
            original = live.score_thread(tree, start, 10)
            future = tree["thread"]["replies"][2]
            future["post"]["record"]["createdAt"] = (start + timedelta(seconds=900)).isoformat()
            future["post"]["author"]["did"] = "CHANGED_FUTURE_SECRET"
            changed = live.score_thread(tree, start, 10)
            del tree["thread"]["replies"][2]
            deleted = live.score_thread(tree, start, 10)
            tree["thread"]["replies"].append({"post": {"record": {"createdAt": (start + timedelta(seconds=1000)).isoformat()}, "author": {"did": "NEW_FUTURE_SECRET"}}})
            added = live.score_thread(tree, start, 10)
        self.assertEqual(original, changed)
        self.assertEqual(original, deleted)
        self.assertEqual(original, added)
        self.assertEqual(math.expm1(2.), original["ranking_score"])
        self.assertNotIn("ROOT_SECRET", json.dumps(original))
        self.assertNotIn("OTHER_SECRET", json.dumps(original))
        self.assertEqual({"scoreable", "ranking_score", "scorer_id", "model_sha256",
                          "checkpoint_minutes", "evaluation_status", "model_inputs"}, set(original))


class LoaderTest(unittest.TestCase):
    def _manifest(self, folder: Path, digest: str):
        path = folder / "manifest.json"
        path.write_text(json.dumps({"versions": {"scikit_learn": sklearn.__version__,
            "numpy": np.__version__}, "models": {"10": {"filename": "bluesky_local_rf_T10.joblib",
            "sha256": digest, "evaluation_status": "not_evaluated"}}}), encoding="utf-8")
        return path

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with patch.object(live, "MANIFEST", self._manifest(folder, "a" * 64)), patch.object(live, "ARTIFACTS", folder):
                with self.assertRaisesRegex(live.LocalModelError, "LocalModelMissingFile"):
                    live.load_model(10)

    def test_hash_mismatch_never_loads_joblib(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "bluesky_local_rf_T10.joblib").write_bytes(b"wrong")
            with patch.object(live, "MANIFEST", self._manifest(folder, "a" * 64)), patch.object(live, "ARTIFACTS", folder), patch.object(live.joblib, "load") as loader:
                with self.assertRaisesRegex(live.LocalModelError, "LocalModelHashMismatch"):
                    live.load_model(10)
                loader.assert_not_called()

    def test_version_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            path = self._manifest(folder, "a" * 64)
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["versions"]["numpy"] = "wrong_version"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(live, "MANIFEST", path):
                with self.assertRaisesRegex(live.LocalModelError, "LocalModelVersionMismatch"):
                    live.load_model(10)


if __name__ == "__main__":
    unittest.main()

"""Offline synchronous contracts for the Bluesky local system path."""
from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.models.schema import InterventionDecision, RadarThread
from app.routers import radar
from app.services import intervention_agent, intervention_policy, manual_intervention_mvp
from effective_models.bluesky_local_rf import config as local_config

ROOT = Path(__file__).resolve().parents[3]
BACKEND = Path(__file__).resolve().parents[2]

_IMPORT_PROBE = r'''
import socket, sys
from pathlib import Path
from sqlalchemy.schema import MetaData
MetaData.create_all = lambda self, *args, **kwargs: None
def reject_connection(*args, **kwargs):
    raise AssertionError("UnexpectedConnection")
socket.socket.connect = reject_connection
mode = sys.argv[1]
root = Path.cwd().parent if mode == "container" else Path.cwd()
if mode == "container":
    assert str(root) not in sys.path
if mode == "triage":
    sys.modules["triage_pipeline"] = None
elif mode == "model":
    sys.modules["effective_models.bluesky_local_rf"] = None
from app.services import bluesky_local_runtime as runtime
assert str(root) in sys.path
assert runtime.checkpoint_for_elapsed(601) == 10
assert runtime.checkpoint_for_elapsed(599) is None
import app.main
if mode in ("triage", "model"):
    try:
        runtime.load_model(10)
    except runtime.LocalModelError as error:
        assert str(error) == "LocalModelRuntimeUnavailable"
    else:
        raise AssertionError("MissingRuntimeNotRejected")
else:
    runtime.load_model(10)
print("IMPORT_OK")
'''


class _Query:
    def __init__(self, rows):
        self.rows = rows

    def filter(self, *_args):
        return self

    def all(self):
        return self.rows

    def order_by(self, *_args): return self
    def limit(self, *_args): return self
    def filter_by(self, **_kwargs): return self
    def first(self): return None


class _Session:
    def __init__(self, rows):
        self.rows = rows
        self.added = []
        self.commits = 0

    def query(self, model):
        if model is InterventionDecision:
            return _Query(self.rows)
        if model is RadarThread:
            return _Query(self.rows)
        raise AssertionError("UnexpectedQuery")

    def add(self, row): self.added.append(row)
    def commit(self): self.commits += 1


class LocalSyncTest(unittest.TestCase):
    def _probe_import(self, mode: str):
        env = os.environ.copy()
        env["DATABASE_URL"] = "postgresql://offline:offline@localhost:15432/offline"
        env["PYTHONPATH"] = str(BACKEND)
        result = subprocess.run([sys.executable, "-c", _IMPORT_PROBE, mode],
                                cwd=BACKEND if mode == "container" else ROOT,
                                env=env, capture_output=True, text=True, timeout=25)
        self.assertEqual(0, result.returncode)
        self.assertIn("IMPORT_OK", result.stdout)
        if mode in ("triage", "model"):
            self.assertEqual(1, result.stdout.count("[bluesky local model] runtime unavailable"))
        else:
            self.assertNotIn("runtime unavailable", result.stdout)

    def test_checkpoint_grid_matches_frozen_model(self):
        self.assertEqual(intervention_policy.CHECKPOINTS_MINUTES, local_config.CUTOFFS)

    def test_main_import_without_triage_pipeline(self):
        self._probe_import("triage")

    def test_main_import_without_local_model_package(self):
        self._probe_import("model")

    def test_main_import_from_backend_only_path(self):
        self._probe_import("container")

    def test_unique_three_action_budget_count(self):
        rows = [SimpleNamespace(post_uri="one", action="hard"),
                SimpleNamespace(post_uri="one", action="soft"),
                SimpleNamespace(post_uri="two", action="escalate_now")]
        self.assertEqual({"one", "two"}, radar._recent_intervened_post_uris(_Session(rows), "event"))

    def test_ambiguous_downgrade_is_shared(self):
        c = intervention_policy.Candidate("post", "event", 8.0, "likely_false", 0.9)
        selection = intervention_policy.select_for_checkpoint([c], 10, 0, 50)
        result = manual_intervention_mvp.recommendation_from_selection(
            c, selection, {"evidence": [{"stance": "refutes", "url": "u"}]}, True)
        self.assertEqual("soft", result["action"])
        self.assertEqual(manual_intervention_mvp.ACTION_STRENGTH["soft"], result["action_strength"])

    def test_agent_single_tool_has_no_batch_or_pheme_path(self):
        self.assertFalse(hasattr(intervention_agent, "run_batch_selection"))
        self.assertFalse(hasattr(intervention_agent, "BATCH_TOOLS"))
        self.assertFalse(hasattr(intervention_agent, "SYSTEM_PROMPT_BATCH"))
        self.assertNotIn("predict_impact", intervention_agent.__dict__)
        self.assertNotIn("build_cumulative_features", intervention_agent.__dict__)
        self.assertNotIn("earlier checkpoint", intervention_agent.SYSTEM_PROMPT)

    def test_due_review_excludes_recently_intervened_post(self):
        created = datetime.now(timezone.utc) - timedelta(minutes=11)
        thread = SimpleNamespace(id="synthetic", last_seen_at=created, representative_text="claim",
                                 members=[{"uri": "prior", "text": "claim"}, {"uri": "new", "text": "claim"}])
        db = _Session([thread])
        with (patch.object(intervention_agent, "is_confirmed_true", return_value=False),
              patch.object(radar, "_member_candidates", return_value=[("prior", created, 2.0), ("new", created, 1.0)]),
              patch.object(radar, "_recent_intervened_post_uris", return_value={"prior"})):
            groups = radar._due_for_review(db)
        self.assertEqual(1, len(groups))
        self.assertEqual([("new", created)], groups[0][2])

    def test_confirmed_true_auto_dismiss_remains(self):
        created = datetime.now(timezone.utc) - timedelta(minutes=11)
        thread = SimpleNamespace(id="synthetic", last_seen_at=created, representative_text="claim",
                                 members=[{"uri": "synthetic-post", "text": "claim"}])
        db = _Session([thread])
        with (patch.object(intervention_agent, "is_confirmed_true", return_value=True),
              patch.object(radar, "_member_candidates", return_value=[("synthetic-post", created, 1.0)]),
              patch.object(radar, "_recent_intervened_post_uris", return_value=set())):
            groups = radar._due_for_review(db)
        self.assertEqual([], groups)
        self.assertEqual(1, db.commits)
        self.assertEqual("dismiss", db.added[0].action)


if __name__ == "__main__":
    unittest.main()

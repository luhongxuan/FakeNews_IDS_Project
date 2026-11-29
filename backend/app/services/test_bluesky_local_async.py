"""Offline asyncio contracts; run by the guarded per-file backend runner."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from app.models.schema import InterventionDecision, RadarThread, VerificationReport
from app.routers import radar
from app.services import bluesky_source, intervention_agent, intervention_features, intervention_model, intervention_policy
from effective_models.bluesky_local_rf import live

_ROOT = __import__("pathlib").Path(__file__).resolve().parents[3]
_BACKEND = _ROOT / "backend"
_UNAVAILABLE_ENDPOINT_PROBE = r'''
import asyncio, socket, sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from sqlalchemy.schema import MetaData
MetaData.create_all = lambda self, *args, **kwargs: None
_connect = socket.socket.connect
def check(address):
    if isinstance(address, tuple):
        host, port = address[0], address[1]
        if host not in ("127.0.0.1", "::1") or port in (5432, 15432, 11434, 8000):
            raise AssertionError("UnexpectedConnection")
def guarded(self, address):
    check(address)
    return _connect(self, address)
socket.socket.connect = guarded
if sys.platform == "win32":
    from asyncio import windows_events
    _async_connect = windows_events.IocpProactor.connect
    def guarded_async(self, conn, address):
        check(address)
        return _async_connect(self, conn, address)
    windows_events.IocpProactor.connect = guarded_async
if sys.argv[1] == "triage":
    sys.modules["triage_pipeline"] = None
else:
    sys.modules["effective_models.bluesky_local_rf"] = None
import app.main
from app.models.schema import RadarThread
from app.routers import radar
from fastapi import HTTPException
class Query:
    def filter_by(self, **kwargs): return self
    def first(self): return thread
class Session:
    def __init__(self): self.added = []; self.commits = 0
    def query(self, model):
        assert model is RadarThread
        return Query()
    def add(self, value): self.added.append(value)
    def commit(self): self.commits += 1
    def close(self): pass
thread = SimpleNamespace(id="synthetic", representative_uri="synthetic-post",
    representative_created_at=datetime.now(timezone.utc)-timedelta(minutes=11),
    representative_text="synthetic", members=[])
db = Session(); scheduler_db = Session()
async def run():
    with (patch.object(radar, "_resolve_post", return_value=("synthetic-post", thread.representative_created_at)),
          patch.object(radar, "_verification_context", return_value=("synthetic", None, "synthetic", False)),
          patch.object(radar, "SessionLocal", return_value=scheduler_db),
          patch.object(radar, "_due_for_review", return_value=[(thread, 10, [("synthetic-post", thread.representative_created_at)])]),
          patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock()) as fetch):
        calls = (radar.get_radar_intervention_score("synthetic", "synthetic-post", db),
                 radar.manual_policy_decision("synthetic", "synthetic-post", False, db),
                 radar.review_radar_thread_intervention("synthetic", "synthetic-post", db))
        for call in calls:
            try:
                await call
            except HTTPException as error:
                assert error.status_code == 503
                assert error.detail == "LocalModelRuntimeUnavailable"
            else:
                raise AssertionError("Missing503")
        await radar._review_due_threads_tick()
        fetch.assert_not_awaited()
    assert not db.added and not scheduler_db.added and scheduler_db.commits == 0
asyncio.run(run())
print("STATUS_OK")
'''

ROOT_ID = "ROOT_AUTHOR_SENTINEL_731"
REPLY_ID = "REPLY_AUTHOR_SENTINEL_947"
NOW = datetime.now(timezone.utc)


def raw_tree(with_reply=True):
    root = {"post": {"author": {"did": ROOT_ID}, "record": {"text": "synthetic", "createdAt": NOW.isoformat()}},
            "replies": []}
    if with_reply:
        root["replies"].append({"post": {"author": {"did": REPLY_ID},
            "record": {"createdAt": (NOW + timedelta(seconds=1)).isoformat()}}})
    return {"thread": root}


def score(value=12.0):
    return {"scoreable": True, "ranking_score": value, "scorer_id": "bluesky_local_rf",
            "model_sha256": "synthetic", "checkpoint_minutes": 10,
            "evaluation_status": "reproduced_exploratory_study",
            "model_inputs": {"n_other": 1.0}}


def fake_thread():
    return SimpleNamespace(id=uuid.uuid4(), representative_uri="synthetic-post",
        representative_created_at=NOW - timedelta(minutes=11),
        representative_text="synthetic", members=[], last_seen_at=NOW)


class Query:
    def __init__(self, first=None, rows=None):
        self.first_value = first
        self.rows = rows or []

    def filter_by(self, **_kwargs): return self
    def filter(self, *_args): return self
    def order_by(self, *_args): return self
    def limit(self, *_args): return self
    def first(self): return self.first_value
    def all(self): return list(self.rows)
    def count(self): return len(self.rows)


class Session:
    def __init__(self, thread=None, latest=None, reports=None):
        self.thread = thread
        self.latest = latest
        self.reports = reports or {}
        self.added = []
        self.commits = 0

    def query(self, model):
        if model is RadarThread: return Query(first=self.thread)
        if model is InterventionDecision: return Query(first=self.latest)
        if model is VerificationReport: return Query(first=next(iter(self.reports.values()), None))
        raise AssertionError("unexpected query")

    def add(self, row): self.added.append(row)
    def commit(self): self.commits += 1
    def refresh(self, row):
        row.id = row.id or uuid.uuid4()
        row.decided_at = row.decided_at or NOW
    def close(self): pass


class LocalAsyncTest(unittest.IsolatedAsyncioTestCase):
    async def test_missing_import_subprocesses_return_503(self):
        env = os.environ.copy()
        env["DATABASE_URL"] = "postgresql://offline:offline@localhost:15432/offline"
        env["PYTHONPATH"] = str(_BACKEND)
        for mode in ("triage", "model"):
            result = subprocess.run([sys.executable, "-c", _UNAVAILABLE_ENDPOINT_PROBE, mode],
                                    cwd=_ROOT, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(0, result.returncode)
            self.assertIn("STATUS_OK", result.stdout)

    async def test_runtime_unavailable_returns_503_and_scheduler_writes_nothing(self):
        thread = fake_thread()
        db = Session(thread)
        scheduler_db = Session(thread)
        with (patch.object(radar.local_live, "_live", None),
              patch.object(intervention_model, "predict_impact", side_effect=AssertionError("PhemePathUsed")),
              patch.object(intervention_model, "_load_bundle", side_effect=AssertionError("PhemePathUsed")),
              patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock()) as fetch,
              patch.object(radar, "SessionLocal", return_value=scheduler_db),
              patch.object(radar, "_due_for_review", return_value=[(thread, 10, [("synthetic-post", NOW)])]),
              patch("builtins.print")):
            operations = (radar.get_radar_intervention_score(str(thread.id), thread.representative_uri, db),
                          radar.manual_policy_decision(str(thread.id), thread.representative_uri, False, db),
                          radar.review_radar_thread_intervention(str(thread.id), thread.representative_uri, db))
            for operation in operations:
                with self.assertRaises(HTTPException) as caught:
                    await operation
                self.assertEqual(503, caught.exception.status_code)
                self.assertEqual("LocalModelRuntimeUnavailable", caught.exception.detail)
            await radar._review_due_threads_tick()
            fetch.assert_not_awaited()
        self.assertEqual([], db.added)
        self.assertEqual([], scheduler_db.added)
        self.assertEqual(0, scheduler_db.commits)

    async def test_bluesky_fetch_uses_training_tree_shape(self):
        response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"thread": {}})
        client = SimpleNamespace(get=AsyncMock(return_value=response))
        class Context:
            async def __aenter__(self): return client
            async def __aexit__(self, *_args): return None
        with patch.object(bluesky_source.httpx, "AsyncClient", return_value=Context()):
            await bluesky_source.get_post_thread("synthetic-post")
        self.assertEqual({"uri": "synthetic-post", "depth": 100, "parentHeight": 0},
                         client.get.call_args.kwargs["params"])

    async def test_score_and_manual_return_503_before_unscoreable_fetch(self):
        thread = fake_thread()
        db = Session(thread)
        with (patch.object(radar.local_live, "load_model", side_effect=live.LocalModelError("LocalModelMissingFile")),
              patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock()) as fetch):
            for operation in (radar.get_radar_intervention_score(str(thread.id), thread.representative_uri, db),
                              radar.manual_policy_decision(str(thread.id), thread.representative_uri, False, db)):
                with self.assertRaises(HTTPException) as caught:
                    await operation
                self.assertEqual(503, caught.exception.status_code)
            fetch.assert_not_awaited()
            self.assertEqual(0, db.commits)

    async def test_manual_unscoreable_skips_verification_and_leaks_no_author(self):
        thread = fake_thread()
        db = Session(thread)
        with (patch.object(radar.local_live, "load_model", return_value=({}, "synthetic")),
              patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock(return_value=raw_tree(False))),
              patch.object(radar.local_live, "score_thread", return_value={"scoreable": False, "reason": "No observable reply at checkpoint"}),
              patch.object(radar.intervention_agent, "run_batch_verification", new=AsyncMock()) as verify):
            result = await radar.manual_policy_decision(str(thread.id), thread.representative_uri, False, db)
            verify.assert_not_awaited()
        self.assertEqual("deferred_not_scoreable", result["action"])
        self.assertEqual(1, db.commits)
        self.assertFalse(any(marker in json.dumps(result) for marker in (ROOT_ID, REPLY_ID)))
        self.assertFalse(any(marker in json.dumps(db.added[0].report_jsonb) for marker in (ROOT_ID, REPLY_ID)))

    async def test_manual_ignores_old_and_scheduler_cache_rows(self):
        thread = fake_thread()
        key = radar._claim_text_and_key(thread, str(thread.id), thread.representative_uri)[1]
        verification = {"results": {key: {"credibility": "likely_false", "confidence": 0.95}}, "checked_now": []}
        for old_report in ({"policy_version": "old", "source": "manual_live_policy_mvp"},
                           {"policy_version": "live_policy_v2_bluesky_local", "source": "scheduler_policy"}):
            db = Session(thread, latest=SimpleNamespace(report_jsonb=old_report))
            with (patch.object(radar.local_live, "load_model", return_value=({}, "synthetic")),
                  patch.object(radar.local_live, "score_thread", return_value=score()),
                  patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock(return_value=raw_tree())),
                  patch.object(radar.intervention_agent, "run_batch_verification", new=AsyncMock(return_value=verification)) as verify,
                  patch.object(radar, "_recent_intervened_post_uris", return_value=set())):
                result = await radar.manual_policy_decision(str(thread.id), thread.representative_uri, False, db)
            verify.assert_awaited_once()
            self.assertFalse(result["cached_decision"])
            self.assertEqual("bluesky_local_rf", result["scorer_id"])
            self.assertNotIn("predicted_reach", result)

    async def test_scheduler_preflights_before_deferred_row(self):
        thread = fake_thread()
        db = Session(thread)
        with (patch.object(radar, "SessionLocal", return_value=db),
              patch.object(radar, "_due_for_review", return_value=[(thread, 10, [("synthetic-post", NOW)])]),
              patch.object(radar.local_live, "load_model", side_effect=live.LocalModelError("LocalModelHashMismatch")),
              patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock()) as fetch,
              patch("builtins.print") as printed):
            await radar._review_due_threads_tick()
        fetch.assert_not_awaited()
        self.assertEqual([], db.added)
        self.assertEqual(0, db.commits)
        self.assertEqual(1, printed.call_count)
        self.assertFalse(any(marker in str(printed.call_args) for marker in (ROOT_ID, REPLY_ID)))

    async def test_scheduler_ranks_weighted_scores_without_llm_or_verification(self):
        thread = fake_thread()
        db = Session(thread)
        items = [(name, NOW) for name in ("a", "b", "c")]
        scores = {"a": score(12.0), "b": score(15.0), "c": {"scoreable": False, "reason": "No observable reply at checkpoint"}}
        reports = {"a": {"credibility": "likely_false", "confidence": 0.95,
                         "evidence": [{"stance": "refutes", "url": "u"}]},
                   "b": {"credibility": "disputed", "confidence": 0.95,
                         "evidence": [{"stance": "refutes", "url": "u"}]}}
        def cached(_thread, _thread_id, uri, _created): return ("synthetic", None, uri, False)
        def score_for(_json, _created, _checkpoint): return scores[_json["synthetic_uri"]]
        async def fetch(uri): return {"synthetic_uri": uri, **raw_tree()}
        def report_query(model):
            if model is VerificationReport:
                return Query(first=SimpleNamespace(report_jsonb=reports.get(current[0], {})) if current[0] in reports else None)
            return Session.query(db, model)
        current = [None]
        def context(*args):
            current[0] = args[2]
            return cached(*args)
        with (patch.object(radar, "SessionLocal", return_value=db),
              patch.object(radar, "_due_for_review", return_value=[(thread, 10, items)]),
              patch.object(radar, "_recent_intervened_post_uris", return_value=set()),
              patch.object(radar, "_verification_context", side_effect=context),
              patch.object(db, "query", side_effect=report_query),
              patch.object(radar.local_live, "load_model", return_value=({}, "synthetic")),
              patch.object(radar.local_live, "score_thread", side_effect=score_for),
              patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock(side_effect=fetch)),
              patch.object(intervention_policy, "released_cap", return_value=1),
              patch.object(radar.intervention_agent, "run_batch_verification", new=AsyncMock()) as verify,
              patch.object(radar.intervention_agent, "run_intervention_review", new=AsyncMock()) as llm):
            await radar._review_due_threads_tick()
        verify.assert_not_awaited()
        llm.assert_not_awaited()
        self.assertEqual(1, db.commits)
        self.assertEqual({"a": "hard", "b": "deferred_budget", "c": "deferred_not_scoreable"},
                         {row.post_uri: row.action for row in db.added})
        self.assertEqual(12.0, next(row.report_jsonb["priority"] for row in db.added if row.post_uri == "a"))
        self.assertEqual(11.25, next(row.report_jsonb["priority"] for row in db.added if row.post_uri == "b"))
        self.assertFalse(any(marker in json.dumps(row.report_jsonb) for marker in (ROOT_ID, REPLY_ID) for row in db.added))

    async def test_graph_payload_unchanged(self):
        thread = fake_thread()
        expected = {"nodes": [{"id": "synthetic-node"}], "edges": []}
        with (patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock(return_value=raw_tree())),
              patch.object(radar.bluesky_source, "build_cascade_graph", return_value=expected)):
            actual = await radar.get_radar_thread_graph(str(thread.id), thread.representative_uri, Session(thread))
        self.assertEqual({"thread_id": str(thread.id), "post_uri": "synthetic-post",
                          "cutoff_seconds": radar.bluesky_source.CUTOFF_SECONDS, **expected}, actual)

    async def test_agent_messages_and_tool_results_hide_author_and_use_current_checkpoint(self):
        verdict = {"message": {"content": json.dumps({"action": "hold", "confidence": 0.5,
                    "reasoning": "No verified evidence.", "checkpoints_reviewed": [20]})}}
        with (patch.object(intervention_agent.local_live, "score_thread", return_value=score()) as scorer,
              patch.object(intervention_agent, "_call_ollama", new=AsyncMock(return_value=verdict)) as llm):
            result = await intervention_agent.run_intervention_review(Session(), "synthetic", raw_tree(),
                                                                       NOW - timedelta(minutes=11), 11.0,
                                                                       verification_cache_key="synthetic-key")
        self.assertEqual([10], result["checkpoints_reviewed"])
        scorer.assert_called_once()
        self.assertEqual(10, scorer.call_args.args[2])
        self.assertFalse(any(marker in json.dumps(result) for marker in (ROOT_ID, REPLY_ID)))
        self.assertFalse(any(marker in json.dumps(llm.call_args.args[1]) for marker in (ROOT_ID, REPLY_ID)))

    async def test_pheme_functions_are_never_reached(self):
        thread = fake_thread()
        db = Session(thread)
        fail = AssertionError("PhemePathUsed")
        with (patch.object(intervention_model, "predict_impact", side_effect=fail),
              patch.object(intervention_model, "_load_bundle", side_effect=fail),
              patch.object(intervention_features, "build_cumulative_features", side_effect=fail),
              patch.object(radar.local_live, "load_model", return_value=({}, "synthetic")),
              patch.object(radar.local_live, "score_thread", return_value={"scoreable": False, "reason": "No observable reply at checkpoint"}),
              patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock(return_value=raw_tree(False))),
              patch.object(radar, "SessionLocal", return_value=Session()),
              patch.object(radar, "_due_for_review", return_value=[])):
            response = await radar.get_radar_intervention_score(str(thread.id), thread.representative_uri, db)
            await radar.manual_policy_decision(str(thread.id), thread.representative_uri, False, db)
            await radar._review_due_threads_tick()
            intervention_agent._run_rf_tool(raw_tree(), NOW, 11.0, 10)
        self.assertFalse(any(marker in json.dumps(response) for marker in (ROOT_ID, REPLY_ID)))

    async def test_scheduler_ambiguous_uses_post_cache_and_downgrades_hard(self):
        thread = fake_thread()
        db = Session(thread)
        key = "per_post_synthetic"
        cached = SimpleNamespace(report_jsonb={"credibility": "likely_false", "confidence": 0.95,
                                               "evidence": [{"stance": "refutes", "url": "u"}]})
        def query(model):
            if model is VerificationReport: return Query(first=cached)
            return Session.query(db, model)
        with (patch.object(radar, "SessionLocal", return_value=db),
              patch.object(radar, "_due_for_review", return_value=[(thread, 10, [("synthetic-post", NOW)])]),
              patch.object(radar, "_recent_intervened_post_uris", return_value=set()),
              patch.object(radar, "_verification_context", return_value=("synthetic", None, key, True)),
              patch.object(db, "query", side_effect=query),
              patch.object(radar.local_live, "load_model", return_value=({}, "synthetic")),
              patch.object(radar.local_live, "score_thread", return_value=score()),
              patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock(return_value=raw_tree()))):
            await radar._review_due_threads_tick()
        self.assertEqual("soft", db.added[0].action)
        self.assertEqual(key, db.added[0].report_jsonb["verification_cache_key"])
        self.assertTrue(db.added[0].report_jsonb["is_ambiguous_cluster"])


if __name__ == "__main__":
    unittest.main()

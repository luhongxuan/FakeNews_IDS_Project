"""Offline asyncio contracts for the bounded verification worker."""
from __future__ import annotations

import copy
import os
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

os.environ.setdefault("DATABASE_URL", "postgresql://offline:offline@localhost:15432/offline")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.models.schema import InterventionDecision, VerificationReport
from app.routers import radar
from app.services import auto_verification as auto
from app.services import manual_intervention_mvp as mvp
from app.services import intervention_features, intervention_model

NOW = datetime(2026, 11, 29, tzinfo=timezone.utc)
REPORT = {"credibility": "likely_false", "confidence": 0.9,
          "evidence": [{"stance": "refutes", "url": "u"}],
          "tool_calls": [{"name": "search_web", "result_count": 1}]}


def item(uri: str, checkpoint: int = 10, score: float = 12.0, key: str = "key"):
    data = {"policy_version": mvp.POLICY_VERSION, "ranking_score": score,
            "scorer_id": "bluesky_local_rf", "checkpoint_minutes": checkpoint,
            "model_sha256": "synthetic", "evaluation_status": "not_evaluated"}
    decision = SimpleNamespace(thread_id="event", post_uri=uri, checkpoint_minutes=checkpoint,
                               report_jsonb=data, action="needs_verification", decided_at=NOW)
    thread = SimpleNamespace(id="event")
    return auto.CandidateRow(decision, thread, NOW, key, False, "synthetic claim", None)


class Query:
    def __init__(self, report): self.report = report
    def filter_by(self, **_kwargs): return self
    def first(self): return self.report


class DB:
    def __init__(self, reports=None):
        self.reports = reports or {}
        self.added = []
        self.commits = 0
        self.closed = False
        self.current_key = None

    def query(self, model):
        if model is VerificationReport:
            db = self
            class ReportQuery:
                def filter_by(self, **kwargs):
                    db.current_key = kwargs["thread_id"]
                    return self
                def first(self): return db.reports.get(db.current_key)
            return ReportQuery()
        raise AssertionError("UnexpectedQuery")

    def add(self, row): self.added.append(row)
    def commit(self): self.commits += 1
    def close(self): self.closed = True


class AutoVerificationAsyncTest(unittest.IsolatedAsyncioTestCase):
    async def test_scheduler_without_report_writes_pending_without_llm(self):
        thread = SimpleNamespace(id="event")
        created = NOW - timedelta(minutes=11)
        class SchedulerDB(DB):
            def query(self, model):
                if model is VerificationReport: return Query(None)
                raise AssertionError("UnexpectedQuery")
        db = SchedulerDB()
        score = {"scoreable": True, "ranking_score": 7.5, "scorer_id": "bluesky_local_rf",
                 "model_sha256": "synthetic", "checkpoint_minutes": 10,
                 "evaluation_status": "reproduced_exploratory_study", "model_inputs": {"n_other": 1}}
        with (patch.object(radar, "SessionLocal", return_value=db),
              patch.object(radar, "_due_for_review", return_value=[(thread, 10, [("post", created)])]),
              patch.object(radar, "_recent_intervened_post_uris", return_value=set()),
              patch.object(radar, "_verification_context", return_value=("synthetic", None, "key", False)),
              patch.object(radar.local_live, "load_model", return_value=({}, "synthetic")),
              patch.object(radar.local_live, "score_thread", return_value=score),
              patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock(return_value={"thread": {}})),
              patch.object(radar.intervention_agent, "run_batch_verification", new=AsyncMock()) as verify,
              patch.object(radar.intervention_agent, "_call_ollama", new=AsyncMock()) as llm):
            await radar._review_due_threads_tick()
        verify.assert_not_awaited()
        llm.assert_not_awaited()
        self.assertEqual(1, len(db.added))
        self.assertEqual("needs_verification", db.added[0].action)
        self.assertEqual(7.5, db.added[0].report_jsonb["ranking_score"])
        self.assertEqual("not_checked", db.added[0].report_jsonb["verification_status"])

    async def test_disabled_and_remote_never_probe_or_verify(self):
        for flag, base in (("0", "http://localhost:11434"),
                           ("true", "http://localhost:11434"),
                           ("1", "https://remote.example"),
                           ("1", "http://localhost.example.com")):
            probe = AsyncMock(return_value=True)
            verifier = AsyncMock()
            result = await auto.auto_verify_tick(auto.WorkerState(), flag=flag, api_base=base,
                                                  probe=probe, verifier=verifier,
                                                  db_factory=lambda: (_ for _ in ()).throw(AssertionError("UnexpectedDB")))
            self.assertEqual("disabled", result["status"])
            probe.assert_not_awaited()
            verifier.assert_not_awaited()

    async def test_ollama_outage_skips_rows_and_logs_once(self):
        state = auto.WorkerState()
        probe = AsyncMock(return_value=False)
        verifier = AsyncMock()
        with patch("builtins.print") as printed:
            for _ in range(2):
                result = await auto.auto_verify_tick(state, flag="1", api_base="http://localhost:11434",
                    probe=probe, verifier=verifier,
                    db_factory=lambda: (_ for _ in ()).throw(AssertionError("UnexpectedDB")))
                self.assertEqual({"status": "ollama_unavailable", "new_checks": 0, "rows": 0}, result)
        self.assertEqual(1, printed.call_count)
        verifier.assert_not_awaited()
        self.assertEqual({}, state.failures)

    async def test_existing_report_applies_to_same_key_without_new_check(self):
        rows = [item("a", score=12), item("b", score=9)]
        old = [copy.deepcopy(x.decision.report_jsonb) for x in rows]
        db = DB({"key": SimpleNamespace(report_jsonb=REPORT)})
        verifier = AsyncMock()
        with (patch.object(auto, "_pending_candidates", return_value=rows),
              patch("app.routers.radar._recent_intervened_post_uris", return_value=set())):
            result = await auto.auto_verify_tick(auto.WorkerState(), flag="1", api_base="http://localhost:11434",
                probe=AsyncMock(return_value=True), verifier=verifier, db_factory=lambda: db, now=NOW)
        verifier.assert_not_awaited()
        self.assertEqual(0, result["new_checks"])
        self.assertEqual(2, result["rows"])
        self.assertEqual(2, len(db.added))
        self.assertEqual([12, 9], [row.report_jsonb["ranking_score"] for row in db.added])
        self.assertTrue(all(row.report_jsonb["verification_trigger"] == "cache" for row in db.added))
        self.assertEqual(old, [x.decision.report_jsonb for x in rows])

    async def test_one_key_per_round_and_saved_score(self):
        rows = [item("a", 10, 4, "one"), item("b", 10, 10, "two"), item("c", 20, 100, "three")]
        db = DB()
        async def verify(_db, payload, _checkpoint):
            return {"results": {payload[0]["cluster_thread_id"]: REPORT}}
        verifier = AsyncMock(side_effect=verify)
        state = auto.WorkerState()
        with (patch.object(auto, "_pending_candidates", return_value=rows),
              patch("app.routers.radar._recent_intervened_post_uris", return_value=set())):
            first = await auto.auto_verify_tick(state, flag="1", api_base="http://localhost:11434",
                probe=AsyncMock(return_value=True), verifier=verifier, db_factory=lambda: db, now=NOW)
        self.assertEqual(1, first["new_checks"])
        self.assertEqual(1, len(verifier.call_args.args[1]))
        self.assertEqual("two", verifier.call_args.args[1][0]["cluster_thread_id"])
        self.assertEqual(10, db.added[0].report_jsonb["ranking_score"])
        self.assertEqual(10, db.added[0].checkpoint_minutes)
        self.assertEqual("auto", db.added[0].report_jsonb["verification_trigger"])
        self.assertEqual(1, state.cursor)

    async def test_failure_backoff_then_terminal_row(self):
        row = item("a")
        db = DB()
        verifier = AsyncMock(return_value={"results": {"key": {"credibility": "agent_failure"}}})
        state = auto.WorkerState()
        with (patch.object(auto, "_pending_candidates", return_value=[row]),
              patch("app.routers.radar._recent_intervened_post_uris", return_value=set())):
            first = await auto.auto_verify_tick(state, flag="1", api_base="http://localhost:11434",
                probe=AsyncMock(return_value=True), verifier=verifier, db_factory=lambda: db, now=NOW)
            blocked = await auto.auto_verify_tick(state, flag="1", api_base="http://localhost:11434",
                probe=AsyncMock(return_value=True), verifier=verifier, db_factory=lambda: db,
                now=NOW + timedelta(minutes=59))
            second = await auto.auto_verify_tick(state, flag="1", api_base="http://localhost:11434",
                probe=AsyncMock(return_value=True), verifier=verifier, db_factory=lambda: db,
                now=NOW + timedelta(minutes=60))
            again = await auto.auto_verify_tick(state, flag="1", api_base="http://localhost:11434",
                probe=AsyncMock(return_value=True), verifier=verifier, db_factory=lambda: db,
                now=NOW + timedelta(days=2))
        self.assertEqual((0, 0, 1, 0), (first["rows"], blocked["rows"], second["rows"], again["rows"]))
        self.assertEqual(2, verifier.await_count)
        self.assertEqual("deferred_agent_failure", db.added[0].action)
        self.assertEqual("failed", db.added[0].report_jsonb["verification_status"])

    async def test_inflight_does_not_write_or_backoff(self):
        db = DB()
        state = auto.WorkerState()
        with patch.object(auto, "_pending_candidates", return_value=[item("a")]):
            result = await auto.auto_verify_tick(state, flag="1", api_base="http://localhost:11434",
                probe=AsyncMock(return_value=True), db_factory=lambda: db,
                verifier=AsyncMock(return_value={"results": {"key": {"credibility": "deferred_inflight"}}}), now=NOW)
        self.assertEqual("inflight", result["status"])
        self.assertEqual([], db.added)
        self.assertEqual({}, state.failures)

    async def test_failure_log_has_no_identifier_and_never_calls_pheme(self):
        marker = "PRIVATE_AUTHOR_MARKER"
        pending = item("synthetic-post")
        pending.claim_text = marker
        db = DB()
        with (patch.object(auto, "_pending_candidates", return_value=[pending]),
              patch.object(intervention_model, "predict_impact", side_effect=AssertionError("PhemePathUsed")),
              patch.object(intervention_model, "_load_bundle", side_effect=AssertionError("PhemePathUsed")),
              patch.object(intervention_features, "build_cumulative_features", side_effect=AssertionError("PhemePathUsed")),
              patch("builtins.print") as printed):
            result = await auto.auto_verify_tick(auto.WorkerState(), flag="1", api_base="http://localhost:11434",
                probe=AsyncMock(return_value=True), db_factory=lambda: db,
                verifier=AsyncMock(side_effect=RuntimeError(marker)), now=NOW)
        self.assertEqual("verification_failed", result["status"])
        self.assertEqual([], db.added)
        self.assertFalse(marker in str(printed.call_args_list))


if __name__ == "__main__":
    unittest.main()

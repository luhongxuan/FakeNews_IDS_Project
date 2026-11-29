"""Offline event-loop contracts for per-text verification routing; Claude runs these."""
from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from app.models.schema import VerificationReport
from app.routers import radar
from app.services import auto_verification as auto, intervention_agent, manual_intervention_mvp as mvp
from app.services.test_per_text_cache_sync import DB, FIRST_TEXT_KEY, thread_with_posts


def score():
    return {"scoreable": True, "ranking_score": 12.0, "scorer_id": "bluesky_local_rf",
            "model_sha256": "synthetic", "checkpoint_minutes": 10,
            "evaluation_status": "reproduced_exploratory_study"}


def pending(thread, index, version=None):
    return SimpleNamespace(thread_id=str(thread.id), post_uri=thread.members[index]["uri"],
        checkpoint_minutes=10, action="needs_verification", decided_at=datetime.now(timezone.utc),
        report_jsonb={"policy_version": version or mvp.POLICY_VERSION,
                      "ranking_score": 12.0, "model_sha256": "synthetic"})


class PerTextCacheAsyncTest(unittest.IsolatedAsyncioTestCase):
    async def test_31_distinct_texts_scheduler_only_one_uses_report(self):
        thread = thread_with_posts()
        items = [(member["uri"], thread.representative_created_at) for member in thread.members]
        for credibility, expected in (("likely_false", "hard"), ("disputed", "soft"),
                                      ("likely_true", "none")):
            with self.subTest(credibility=credibility):
                report = {"credibility": credibility, "confidence": 0.95,
                          "evidence": [{"stance": "refutes", "url": "synthetic"}]}
                db = DB(thread, {FIRST_TEXT_KEY: SimpleNamespace(report_jsonb=report)})
                with (patch.object(radar, "SessionLocal", return_value=db),
                      patch.object(radar, "_due_for_review", return_value=[(thread, 10, items)]),
                      patch.object(radar, "_recent_intervened_post_uris", return_value=set()),
                      patch.object(radar.event_clustering_v2, "is_cluster_claim_ambiguous", return_value=False),
                      patch.object(radar.local_live, "load_model", return_value=({}, "synthetic")),
                      patch.object(radar.local_live, "score_thread", return_value=score()),
                      patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock(return_value={"thread": {}})),
                      patch.object(radar.intervention_agent, "run_batch_verification", new=AsyncMock()) as verify):
                    await radar._review_due_threads_tick()
                verify.assert_not_awaited()
                self.assertEqual(31, len(db.added))
                self.assertEqual(expected, db.added[0].action)
                self.assertTrue(all(row.action == "needs_verification" for row in db.added[1:]))
                self.assertLessEqual(sum(row.action in ("hard", "soft") for row in db.added), 1)

    async def test_legacy_keys_are_invisible_to_verify_manual_and_scheduler(self):
        thread = thread_with_posts(1)
        old_event = radar._verify_cache_key(str(thread.id))
        old_post = radar._verify_cache_key(f"{thread.id}:post-00")
        legacy = SimpleNamespace(report_jsonb={"credibility": "likely_true", "confidence": 0.95})
        key = FIRST_TEXT_KEY
        claim = thread.members[0]["text"]

        db = DB(thread, {old_event: legacy, old_post: legacy})
        with self.assertRaises(HTTPException) as missing:
            radar.get_radar_verification(str(thread.id), "post-00", db)
        self.assertEqual(404, missing.exception.status_code)

        verify = AsyncMock(return_value={"credibility": "unverified", "confidence": 0.0})
        with (patch.object(radar, "run_verification", new=verify),
              patch.object(radar.intervention_agent, "persist_verification_check",
                           side_effect=lambda _db, _key, _event, _cutoff, _checked, report: report)):
            await radar.verify_radar_thread(str(thread.id), "post-00", False, None, db)
        self.assertEqual((key, "radar", claim), verify.call_args.args[1:4])

        batch = AsyncMock(return_value={"results": {key: {"credibility": "unverified", "confidence": 0.0}},
                                       "checked_now": [key]})
        manual_db = DB(thread, {old_event: legacy, old_post: legacy})
        with (patch.object(radar.local_live, "load_model", return_value=({}, "synthetic")),
              patch.object(radar.local_live, "score_thread", return_value=score()),
              patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock(return_value={"thread": {}})),
              patch.object(radar.intervention_agent, "run_batch_verification", new=batch),
              patch.object(radar, "_recent_intervened_post_uris", return_value=set())):
            result = await radar.manual_policy_decision(str(thread.id), "post-00", False, manual_db)
        self.assertEqual("insufficient_evidence", result["action"])
        self.assertEqual(key, batch.call_args.args[1][0]["cluster_thread_id"])
        self.assertEqual(claim, batch.call_args.args[1][0]["claim_text"])

        scheduler_db = DB(thread, {old_event: legacy, old_post: legacy})
        with (patch.object(radar, "SessionLocal", return_value=scheduler_db),
              patch.object(radar, "_due_for_review", return_value=[(
                  thread, 10, [("post-00", thread.representative_created_at)])]),
              patch.object(radar, "_recent_intervened_post_uris", return_value=set()),
              patch.object(radar.local_live, "load_model", return_value=({}, "synthetic")),
              patch.object(radar.local_live, "score_thread", return_value=score()),
              patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock(return_value={"thread": {}}))):
            await radar._review_due_threads_tick()
        self.assertEqual("needs_verification", scheduler_db.added[0].action)
        self.assertEqual(key, scheduler_db.added[0].report_jsonb["verification_cache_key"])

        auto_db = DB(thread, {old_event: legacy, old_post: legacy}, [pending(thread, 0)])
        verifier = AsyncMock(return_value={"results": {}})
        tick = await auto.auto_verify_tick(auto.WorkerState(), db_factory=lambda: auto_db,
            probe=AsyncMock(return_value=True), verifier=verifier, flag="1",
            api_base="http://localhost:11434", now=datetime.now(timezone.utc))
        self.assertEqual(1, tick["new_checks"])
        self.assertEqual(key, verifier.call_args.args[1][0]["cluster_thread_id"])
        self.assertEqual(claim, verifier.call_args.args[1][0]["claim_text"])

    async def test_single_review_status_tool_receives_text_key(self):
        thread = thread_with_posts(1)
        key = FIRST_TEXT_KEY
        legacy = SimpleNamespace(report_jsonb={"credibility": "likely_true", "confidence": 0.95})
        db = DB(thread, {radar._verify_cache_key(str(thread.id)): legacy})
        reply = AsyncMock(side_effect=[
            {"message": {"content": "", "tool_calls": [{"function": {
                "name": "get_verification_status", "arguments": {}}}]}},
            {"message": {"content": json.dumps({"action": "hold", "confidence": 0.1,
                                                  "reasoning": "synthetic", "checkpoints_reviewed": [10]})}},
        ])
        with (patch.object(intervention_agent.local_live, "score_thread", return_value=score()),
              patch.object(intervention_agent, "_call_ollama", new=reply)):
            decision = await intervention_agent.run_intervention_review(
                db, str(thread.id), {"thread": {}}, thread.representative_created_at, 11.0,
                verification_cache_key=key)
        status = next(call["result"] for call in decision["tool_calls"]
                      if call["name"] == "get_verification_status")
        self.assertEqual("unverified", status["credibility"])

        review = AsyncMock(return_value={"action": "hold", "confidence": 0.0,
                                       "reasoning": "synthetic", "checkpoints_reviewed": [10], "tool_calls": []})
        with (patch.object(radar.local_live, "load_model", return_value=({}, "synthetic")),
              patch.object(radar.bluesky_source, "get_post_thread", new=AsyncMock(return_value={"thread": {}})),
              patch.object(radar.intervention_agent, "run_intervention_review", new=review)):
            await radar.review_radar_thread_intervention(str(thread.id), "post-00", DB(thread))
        self.assertEqual(key, review.call_args.kwargs["verification_cache_key"])

    async def test_auto_checks_distinct_texts_in_two_rounds_and_v3_becomes_v4(self):
        thread = thread_with_posts(2)
        key0 = radar._claim_text_and_key(thread, str(thread.id), "post-00")[1]
        key1 = radar._claim_text_and_key(thread, str(thread.id), "post-01")[1]
        rows = [pending(thread, 0, "live_policy_v3_evidence_gated"), pending(thread, 1)]
        db = DB(thread)
        state = auto.WorkerState()
        async def verify(_db, payload, _checkpoint):
            return {"results": {payload[0]["cluster_thread_id"]: {
                "credibility": "unverified", "confidence": 0.0}}}
        verifier = AsyncMock(side_effect=verify)
        with (patch.object(auto, "_pending_candidates", side_effect=[
                  [auto.CandidateRow(rows[0], thread, thread.representative_created_at, key0, False,
                                     thread.members[0]["text"], None),
                   auto.CandidateRow(rows[1], thread, thread.representative_created_at, key1, False,
                                     thread.members[1]["text"], None)],
                  [auto.CandidateRow(rows[1], thread, thread.representative_created_at, key1, False,
                                     thread.members[1]["text"], None)], []]),
              patch("app.routers.radar._recent_intervened_post_uris", return_value=set())):
            results = [await auto.auto_verify_tick(state, db_factory=lambda: db,
                probe=AsyncMock(return_value=True), verifier=verifier, flag="1",
                api_base="http://localhost:11434", now=datetime.now(timezone.utc)) for _ in range(3)]
        self.assertEqual([1, 1, 0], [result["new_checks"] for result in results])
        self.assertEqual([key0, key1], [call.args[1][0]["cluster_thread_id"] for call in verifier.await_args_list])
        self.assertEqual(2, len(db.added))
        self.assertTrue(all(row.report_jsonb["policy_version"] == mvp.POLICY_VERSION for row in db.added))

    async def test_second_failure_only_ends_selected_text_key(self):
        thread = thread_with_posts(2)
        key0 = radar._claim_text_and_key(thread, str(thread.id), "post-00")[1]
        key1 = radar._claim_text_and_key(thread, str(thread.id), "post-01")[1]
        items = [auto.CandidateRow(pending(thread, i), thread, thread.representative_created_at,
                 key, False, thread.members[i]["text"], None)
                 for i, key in enumerate((key0, key1))]
        items[0].decision.report_jsonb["ranking_score"] = 20.0
        db = DB(thread)
        state = auto.WorkerState()
        verifier = AsyncMock(side_effect=lambda _db, payload, _cutoff: {
            "results": {payload[0]["cluster_thread_id"]: {"credibility": "agent_failure"}}})
        with (patch.object(auto, "_pending_candidates", return_value=items),
              patch("app.routers.radar._recent_intervened_post_uris", return_value=set())):
            start = datetime.now(timezone.utc)
            await auto.auto_verify_tick(state, db_factory=lambda: db, probe=AsyncMock(return_value=True),
                verifier=verifier, flag="1", api_base="http://localhost:11434", now=start)
            await auto.auto_verify_tick(state, db_factory=lambda: db, probe=AsyncMock(return_value=True),
                verifier=verifier, flag="1", api_base="http://localhost:11434", now=start + timedelta(minutes=60))
        self.assertEqual([key0, key0], [call.args[1][0]["cluster_thread_id"] for call in verifier.await_args_list])
        self.assertEqual(["post-00"], [row.post_uri for row in db.added])
        self.assertEqual("deferred_agent_failure", db.added[0].action)
        self.assertNotIn(key1, state.terminal)


if __name__ == "__main__":
    unittest.main()

"""Known-answer, event-loop-free checks for the v3 evidence gate and queue."""
from __future__ import annotations

import copy
import os
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("DATABASE_URL", "postgresql://offline:offline@localhost:15432/offline")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.services import auto_verification as auto
from app.services import intervention_policy as policy
from app.services import manual_intervention_mvp as mvp
from app.models.schema import InterventionDecision, RadarThread, VerificationReport

NOW = datetime(2026, 11, 29, tzinfo=timezone.utc)
REFUTES = {"evidence": [{"stance": "refutes", "url": "u"}],
           "tool_calls": [{"name": "search_web", "result_count": 1}]}


def decision(credibility="unverified", confidence=0.0, report=None, *, ambiguous=False, already=0):
    candidate = policy.Candidate("post", "event", 12.0, credibility, confidence)
    eligible = mvp.eligible_for_selection(candidate, report)
    selection = policy.select_for_checkpoint([candidate] if eligible else [], 10, already, 50)
    return mvp.recommendation_from_selection(candidate, selection, report, ambiguous)


def queue_item(name, checkpoint, score, created=NOW):
    row = SimpleNamespace(post_uri=name, checkpoint_minutes=checkpoint,
                          report_jsonb={"ranking_score": score})
    return auto.CandidateRow(row, SimpleNamespace(id="event"), created, "key", False, "", None)


def batch_item(name):
    row = SimpleNamespace(thread_id="event", post_uri=name, checkpoint_minutes=10,
                          report_jsonb={"policy_version": mvp.POLICY_VERSION, "ranking_score": 12.0})
    return auto.CandidateRow(row, SimpleNamespace(id="event"), NOW, "key", False, "", None)


class DecisionDB:
    def __init__(self):
        self.added = []
        self.commits = 0

    def add(self, row):
        self.added.append(row)

    def commit(self):
        self.commits += 1


class EvidenceGateTest(unittest.TestCase):
    def test_agent_failure(self):
        self.assertEqual("deferred_agent_failure", decision("agent_failure", None)["action"])

    def test_inflight(self):
        self.assertEqual("deferred_inflight", decision("deferred_inflight", None)["action"])

    def test_no_report_needs_verification(self):
        result = decision()
        self.assertEqual("needs_verification", result["action"])
        self.assertEqual("not_checked", result["verification_status"])
        self.assertEqual("0%", result["action_strength"])
        self.assertIsNone(result["priority"])
        self.assertNotIn("unresolved", result["reasoning"])

    def test_confirmed_true(self):
        self.assertEqual("none", decision("likely_true", 0.7, {})["action"])

    def test_false_with_refutation_at_exact_boundary(self):
        result = decision("likely_false", 0.7, REFUTES)
        self.assertEqual("hard", result["action"])
        self.assertTrue(result["has_refuting_evidence"])

    def test_disputed_with_refutation(self):
        self.assertEqual("soft", decision("disputed", 0.8, REFUTES)["action"])

    def test_false_without_refutation(self):
        self.assertEqual("insufficient_evidence", decision("likely_false", 0.9, {})["action"])

    def test_refutation_without_url(self):
        self.assertEqual("insufficient_evidence", decision("likely_false", 0.9,
            {"evidence": [{"stance": "refutes", "url": " "}]})["action"])

    def test_malformed_evidence(self):
        self.assertEqual("insufficient_evidence", decision("disputed", 0.9,
            {"evidence": {"stance": "refutes", "url": "u"}})["action"])

    def test_low_confidence_and_unverified_reports(self):
        for credibility in ("likely_false", "likely_true", "unverified"):
            result = decision(credibility, 0.69, REFUTES)
            self.assertEqual("insufficient_evidence", result["action"])
            self.assertIsNone(result["priority"])

    def test_ambiguous_hard_downgrades_to_soft(self):
        self.assertEqual("soft", decision("likely_false", 0.9, REFUTES, ambiguous=True)["action"])

    def test_capacity_and_nonrestrictable_do_not_consume_budget(self):
        self.assertEqual("deferred_budget", decision("likely_false", 0.9, REFUTES, already=9)["action"])
        for report in (None, {}):
            result = decision("unverified", 0.0, report, already=9)
            self.assertIn(result["action"], ("needs_verification", "insufficient_evidence"))
            self.assertIsNone(result["priority"])

    def test_retrieval_empty(self):
        self.assertTrue(mvp.retrieval_empty({"tool_calls": []}))
        self.assertTrue(mvp.retrieval_empty({"tool_calls": [{"name": "search_news", "result_count": 0}]}))
        self.assertFalse(mvp.retrieval_empty(REFUTES))


class AutoQueuePureTest(unittest.TestCase):
    def test_enabled_only_with_exact_flag_and_local_host(self):
        for flag in (None, "0", "true"):
            self.assertFalse(auto.enabled(flag, "http://localhost:11434"))
        self.assertTrue(auto.enabled("1", "http://localhost:11434"))
        self.assertTrue(auto.enabled("1", "http://[::1]:11434"))
        self.assertFalse(auto.enabled("1", "http://localhost.example.com"))
        self.assertFalse(auto.enabled("1", "https://remote.example"))
        self.assertFalse(auto.enabled("1", "//localhost:11434"))
        self.assertFalse(auto.enabled("1", "http://[invalid"))

    def test_age_boundaries(self):
        self.assertTrue(auto.within_day(NOW - timedelta(hours=24), NOW))
        self.assertFalse(auto.within_day(NOW - timedelta(hours=24, seconds=1), NOW))
        self.assertFalse(auto.within_day(None, NOW))

    def test_round_robin_and_ties(self):
        items = [queue_item("newer", 10, 5, NOW),
                 queue_item("older", 10, 5, NOW - timedelta(seconds=1)),
                 queue_item("a", 20, 8), queue_item("b", 20, 8)]
        chosen, cursor = auto.choose_one(items, 0)
        self.assertEqual("newer", chosen.decision.post_uri)
        chosen, cursor = auto.choose_one(items, cursor)
        self.assertEqual("a", chosen.decision.post_uri)
        chosen, _ = auto.choose_one(items, cursor)
        self.assertEqual("newer", chosen.decision.post_uri)
        higher, _ = auto.choose_one(items + [queue_item("highest", 10, 6, NOW-timedelta(minutes=1))], 0)
        self.assertEqual("highest", higher.decision.post_uri)

    def test_failure_backoff_and_terminal_state(self):
        state = auto.WorkerState()
        self.assertFalse(state.failed("key", NOW))
        self.assertFalse(state.can_try("key", NOW + timedelta(minutes=59)))
        self.assertTrue(state.can_try("key", NOW + timedelta(minutes=60)))
        self.assertTrue(state.failed("key", NOW + timedelta(minutes=60)))
        self.assertFalse(state.can_try("key", NOW + timedelta(days=2)))

    def test_only_latest_v3_pending_row(self):
        old = SimpleNamespace(thread_id="event", post_uri="a", action="needs_verification",
                              decided_at=NOW, report_jsonb={"policy_version": mvp.POLICY_VERSION})
        newer = SimpleNamespace(thread_id="event", post_uri="a", action="hard",
                                decided_at=NOW + timedelta(seconds=1), report_jsonb={"policy_version": mvp.POLICY_VERSION})
        v2 = SimpleNamespace(thread_id="event", post_uri="b", action="needs_verification",
                             decided_at=NOW, report_jsonb={"policy_version": "live_policy_v2_bluesky_local"})
        self.assertEqual([], auto.latest_pending([old, newer, v2]))

    def test_candidate_membership_age_and_confirmed_true(self):
        thread = SimpleNamespace(id="event", representative_uri="a",
                                 representative_created_at=NOW - timedelta(hours=24),
                                 members=[{"uri": "old", "created_at": (NOW-timedelta(hours=24, seconds=1)).isoformat()},
                                          {"uri": "missing"}])
        rows = [SimpleNamespace(thread_id="event", post_uri=uri, action="needs_verification",
                 decided_at=NOW, report_jsonb={"policy_version": mvp.POLICY_VERSION})
                for uri in ("a", "old", "missing", "not-member")]
        class Query:
            def __init__(self, values): self.values = values
            def order_by(self, *_args): return self
            def all(self): return self.values
        class DB:
            def query(self, model):
                return Query(rows if model is InterventionDecision else [thread] if model is RadarThread else [])
        with (patch.object(auto.intervention_agent, "is_confirmed_true", return_value=False),
              patch("app.routers.radar._verification_context", return_value=("", None, "key", False))):
            selected = auto._pending_candidates(DB(), NOW)
        self.assertEqual(["a"], [item.decision.post_uri for item in selected])
        with patch.object(auto.intervention_agent, "is_confirmed_true", return_value=True):
            self.assertEqual([], auto._pending_candidates(DB(), NOW))

    def test_same_key_groups_write_earlier_checkpoint_first_with_saved_scores(self):
        def build(uri, checkpoint, score):
            row = SimpleNamespace(thread_id="event", post_uri=uri, checkpoint_minutes=checkpoint,
                report_jsonb={"policy_version": mvp.POLICY_VERSION, "ranking_score": score,
                              "model_sha256": "synthetic", "evaluation_status": "not_evaluated"})
            return auto.CandidateRow(row, SimpleNamespace(id="event"), NOW, "same-key", False, "", None)
        class DB:
            def __init__(self): self.added = []; self.commits = 0
            def add(self, row): self.added.append(row)
            def commit(self): self.commits += 1
        db = DB()
        report = {"credibility": "likely_false", "confidence": 0.9,
                  "evidence": [{"stance": "refutes", "url": "u"}]}
        with patch("app.routers.radar._recent_intervened_post_uris", return_value=set()):
            count = auto._write_decisions(db, [build("late", 20, 4), build("early", 10, 7)], report, "auto")
        self.assertEqual(2, count)
        self.assertEqual([10, 20], [row.checkpoint_minutes for row in db.added])
        self.assertEqual([7, 4], [row.report_jsonb["ranking_score"] for row in db.added])
        self.assertEqual(1, db.commits)

    def test_same_batch_records_selection_time_count_with_and_without_prior_use(self):
        report = {"credibility": "likely_false", "confidence": 0.9, **REFUTES}
        for prior_count in (0, 2):
            with self.subTest(prior_count=prior_count):
                db = DecisionDB()
                prior = {f"prior-{index}" for index in range(prior_count)}
                with patch("app.routers.radar._recent_intervened_post_uris", return_value=prior):
                    count = auto._write_decisions(db, [batch_item("a"), batch_item("b")], report, "auto")
                self.assertEqual(2, count)
                self.assertEqual([prior_count, prior_count],
                                 [row.report_jsonb["already_intervened_count"] for row in db.added])
                self.assertEqual(["hard", "hard"], [row.action for row in db.added])

    def test_cache_flag_follows_trigger_without_mutating_verification_report(self):
        for trigger, expected in (("cache", True), ("auto", False)):
            with self.subTest(trigger=trigger):
                report = {"credibility": "likely_false", "confidence": 0.9, **copy.deepcopy(REFUTES),
                          "from_cache": not expected}
                original = copy.deepcopy(report)
                report_row = VerificationReport(thread_id="key", report_jsonb=report)
                db = DecisionDB()
                with patch("app.routers.radar._recent_intervened_post_uris", return_value=set()):
                    auto._write_decisions(db, [batch_item("a")], report_row.report_jsonb, trigger)
                self.assertEqual(expected, db.added[0].report_jsonb["verification_from_cache"])
                self.assertEqual(trigger, db.added[0].report_jsonb["verification_trigger"])
                self.assertEqual(original, db.added[0].report_jsonb["verification"])
                self.assertEqual(original, report)
                self.assertEqual(original, report_row.report_jsonb)


if __name__ == "__main__":
    unittest.main()

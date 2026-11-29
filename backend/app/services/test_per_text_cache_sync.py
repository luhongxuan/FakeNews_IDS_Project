"""Offline, event-loop-free contracts for the event-plus-text cache."""
from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.models.schema import InterventionDecision, RadarThread, VerificationReport
from app.routers import radar
from app.services import auto_verification, intervention_agent, intervention_policy, manual_intervention_mvp


def thread_with_posts(count=31):
    created = datetime.now(timezone.utc) - timedelta(minutes=11)
    members = [{"uri": f"post-{index:02d}", "text": f"synthetic claim {index:02d}",
                "created_at": created.isoformat(), "reply_count": 100, "repost_count": 0}
               for index in range(count)]
    return SimpleNamespace(id="synthetic-event", representative_uri="post-00",
                           representative_text=members[0]["text"], representative_created_at=created,
                           members=members, last_seen_at=created)


# Frozen before a mutation probe patches the production helper.
FIRST_TEXT_KEY = radar._claim_text_and_key(thread_with_posts(), "synthetic-event", "post-00")[1]


class Query:
    def __init__(self, db, model):
        self.db, self.model, self.filters = db, model, {}

    def filter_by(self, **kwargs):
        self.filters.update(kwargs)
        return self

    def filter(self, *_args): return self
    def order_by(self, *_args): return self
    def limit(self, *_args): return self

    def first(self):
        if self.model is RadarThread:
            return self.db.thread
        if self.model is VerificationReport:
            return self.db.reports.get(self.filters.get("thread_id"))
        if self.model is InterventionDecision:
            return next((row for row in self.db.decisions
                         if row.thread_id == self.filters.get("thread_id")
                         and row.post_uri == self.filters.get("post_uri")), None)
        return None

    def all(self):
        if self.model is RadarThread:
            return [self.db.thread]
        if self.model is InterventionDecision:
            return list(self.db.decisions)
        return []


class DB:
    def __init__(self, thread, reports=None, decisions=None):
        self.thread = thread
        self.reports = reports or {}
        self.decisions = decisions or []
        self.added = []
        self.commits = 0

    def query(self, model): return Query(self, model)
    def add(self, row): self.added.append(row)
    def commit(self): self.commits += 1
    def close(self): pass
    def refresh(self, row):
        row.id = row.id or "synthetic-decision"
        row.decided_at = row.decided_at or datetime.now(timezone.utc)


class PerTextCacheSyncTest(unittest.TestCase):
    def test_key_boundaries_and_ambiguity_independence(self):
        thread = thread_with_posts(2)
        first_text, first_key = radar._claim_text_and_key(thread, str(thread.id), "post-00")
        self.assertEqual(first_text, thread.members[0]["text"])
        thread.members[1]["text"] = first_text
        thread.members[1]["created_at"] = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
        self.assertEqual(first_key, radar._claim_text_and_key(thread, str(thread.id), "post-01")[1])
        thread.members[1]["text"] = "  " + first_text + "  "
        self.assertEqual(first_key, radar._claim_text_and_key(thread, str(thread.id), "post-01")[1])
        thread.members[1]["text"] = first_text + "x"
        self.assertNotEqual(first_key, radar._claim_text_and_key(thread, str(thread.id), "post-01")[1])
        self.assertNotEqual(first_key, radar._claim_text_and_key(thread, "other-event", "post-00")[1])
        with patch.object(radar.event_clustering_v2, "is_cluster_claim_ambiguous", side_effect=(False, True)):
            unambiguous = radar._verification_context(thread, str(thread.id), "post-00", None)
            ambiguous = radar._verification_context(thread, str(thread.id), "post-00", None)
        self.assertEqual(unambiguous[2], ambiguous[2])
        self.assertEqual((False, True), (unambiguous[3], ambiguous[3]))

    def test_31_distinct_texts_only_one_report_applies(self):
        thread = thread_with_posts()
        self.assertEqual(31, len({radar._claim_text_and_key(thread, str(thread.id), m["uri"])[1]
                                  for m in thread.members}))
        for credibility, confidence, expected in (("likely_false", 0.95, "hard"),
                                                   ("disputed", 0.95, "soft"),
                                                   ("likely_true", 0.95, "none")):
            with self.subTest(credibility=credibility):
                report = {"credibility": credibility, "confidence": confidence,
                          "evidence": [{"stance": "refutes", "url": "synthetic"}]}
                db = DB(thread, {FIRST_TEXT_KEY: SimpleNamespace(report_jsonb=report)})
                results = []
                for member in thread.members:
                    key = radar._claim_text_and_key(thread, str(thread.id), member["uri"])[1]
                    row = db.query(VerificationReport).filter_by(thread_id=key).first()
                    evidence = row.report_jsonb if row else None
                    candidate = intervention_policy.Candidate(member["uri"], str(thread.id), 12.0,
                        evidence["credibility"] if evidence else "unverified",
                        evidence["confidence"] if evidence else 0.0)
                    eligible = [candidate] if manual_intervention_mvp.eligible_for_selection(candidate, evidence) else []
                    selection = intervention_policy.select_for_checkpoint(eligible, 10, 0, 50)
                    results.append(manual_intervention_mvp.recommendation_from_selection(
                        candidate, selection, evidence)["action"])
                self.assertEqual(expected, results[0])
                self.assertEqual(["needs_verification"] * 30, results[1:])
                self.assertLessEqual(sum(action in ("hard", "soft") for action in results), 1)

    def test_legacy_event_and_post_keys_do_not_answer_status(self):
        thread = thread_with_posts(1)
        old_event_key = radar._verify_cache_key(str(thread.id))
        old_post_key = radar._verify_cache_key(f"{thread.id}:post-00")
        true_report = SimpleNamespace(report_jsonb={"credibility": "likely_true", "confidence": 0.95})
        db = DB(thread, {old_event_key: true_report, old_post_key: true_report})
        key = radar._claim_text_and_key(thread, str(thread.id), "post-00")[1]
        self.assertEqual("unverified", intervention_agent.get_verification_status_for(db, key)["credibility"])
        self.assertFalse(intervention_agent.is_confirmed_true(db, key))

    def test_only_confirmed_text_is_dismissed_other_posts_are_due(self):
        thread = thread_with_posts()
        db = DB(thread, {FIRST_TEXT_KEY: SimpleNamespace(report_jsonb={
            "credibility": "likely_true", "confidence": 0.95})})
        with patch.object(radar, "_recent_intervened_post_uris", return_value=set()):
            groups = radar._due_for_review(db)
        self.assertEqual(1, len(db.added))
        self.assertEqual("post-00", db.added[0].post_uri)
        self.assertEqual("dismiss", db.added[0].action)
        self.assertEqual(FIRST_TEXT_KEY, db.added[0].report_jsonb["verification_cache_key"])
        self.assertEqual(manual_intervention_mvp.POLICY_VERSION, db.added[0].report_jsonb["policy_version"])
        self.assertEqual(1, db.commits)
        self.assertEqual(30, sum(len(group[2]) for group in groups))

    def test_auto_pending_keeps_other_texts_in_confirmed_event(self):
        thread = thread_with_posts(3)
        now = datetime.now(timezone.utc)
        confirmed_uri = thread.members[1]["uri"]
        confirmed_key = radar._claim_text_and_key(thread, str(thread.id), confirmed_uri)[1]
        decisions = [SimpleNamespace(
            thread_id=str(thread.id), post_uri=member["uri"], action="needs_verification",
            decided_at=now, report_jsonb={"policy_version": manual_intervention_mvp.POLICY_VERSION},
        ) for member in thread.members]
        db = DB(thread, {confirmed_key: SimpleNamespace(report_jsonb={
            "credibility": "likely_true", "confidence": 0.95})}, decisions)
        self.assertTrue(intervention_agent.is_confirmed_true(db, confirmed_key))

        candidates = auto_verification._pending_candidates(db, now)

        self.assertEqual(3, len(candidates))
        self.assertEqual({member["uri"] for member in thread.members},
                         {item.decision.post_uri for item in candidates})
        self.assertIn(confirmed_uri, {item.decision.post_uri for item in candidates})
        self.assertEqual(3, len({item.cache_key for item in candidates}))
        self.assertIn(confirmed_key, {item.cache_key for item in candidates})

    def test_v3_and_v4_pending_are_retained(self):
        now = datetime.now(timezone.utc)
        rows = [SimpleNamespace(thread_id="synthetic-event", post_uri=f"post-{index:02d}",
                 action="needs_verification", decided_at=now,
                 report_jsonb={"policy_version": version})
                for index, version in enumerate(("live_policy_v3_evidence_gated",
                                                  manual_intervention_mvp.POLICY_VERSION))]
        self.assertEqual(2, len(auto_verification.latest_pending(rows)))

    def test_frontend_hides_insufficient_confidence_and_labels_v3(self):
        root = Path(__file__).resolve().parents[3]
        files = [root / "frontend/src/components/InterventionReviewPanel.jsx",
                 root / "frontend/src/components/RadarEventDetail.jsx"]
        for path in files:
            with self.subTest(component=path.name):
                source = path.read_text(encoding="utf-8")
                self.assertIn("舊版規則：查證對象可能是同事件另一則", source)
                self.assertIn("查證結果依事件與貼文文字分開保存", source)
                if path.name == "RadarEventDetail.jsx":
                    self.assertEqual(2, source.count("舊版規則：查證對象可能是同事件另一則"))
                    self.assertIn("policyRun.data.action !== 'insufficient_evidence'", source)
                    self.assertIn("d.action !== 'insufficient_evidence'", source)
                else:
                    self.assertIn("decision.action !== 'insufficient_evidence'", source)


if __name__ == "__main__":
    unittest.main()

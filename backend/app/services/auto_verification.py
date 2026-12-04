"""Bounded, opt-in verification of v3 live decisions awaiting evidence."""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import httpx

from app.database import SessionLocal
from app.models.schema import InterventionDecision, RadarThread, VerificationReport
from app.services import bluesky_source, intervention_agent, intervention_model, intervention_policy, manual_intervention_mvp
from app.services.monitor_state import state as monitor

INTERVAL_SECONDS = 180
BACKOFF_MINUTES = 60
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def enabled(flag: str | None, api_base: str) -> bool:
    try:
        parsed = urlparse(api_base)
        return flag == "1" and parsed.scheme in ("http", "https") and parsed.hostname in LOCAL_HOSTS
    except ValueError:
        return False


def within_day(created_at: datetime | None, now: datetime) -> bool:
    if created_at is None:
        return False
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    age = (now - created_at).total_seconds()
    return 0 <= age <= 86400


def _utc(value: datetime | None) -> datetime:
    if value is None:
        return datetime.min.replace(tzinfo=timezone.utc)
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


@dataclass
class CandidateRow:
    decision: InterventionDecision
    thread: RadarThread
    created_at: datetime
    cache_key: str
    ambiguous: bool
    claim_text: str
    post_date: str | None

    @property
    def score(self) -> float:
        return float((self.decision.report_jsonb or {}).get("ranking_score") or 0.0)


def choose_one(candidates: list[CandidateRow], cursor: int) -> tuple[CandidateRow | None, int]:
    """Round-robin checkpoints; compare scores only within one checkpoint."""
    grid = intervention_policy.CHECKPOINTS_MINUTES
    for step in range(len(grid)):
        index = (cursor + step) % len(grid)
        group = [item for item in candidates if item.decision.checkpoint_minutes == grid[index]]
        if group:
            chosen = min(group, key=lambda item: (-item.score, -_utc(item.created_at).timestamp(),
                                                  item.decision.post_uri))
            return chosen, (index + 1) % len(grid)
    return None, cursor


@dataclass
class WorkerState:
    cursor: int = 0
    failures: dict[str, int] = field(default_factory=dict)
    blocked_until: dict[str, datetime] = field(default_factory=dict)
    terminal: set[str] = field(default_factory=set)
    ollama_down_logged: bool = False

    def can_try(self, key: str, now: datetime) -> bool:
        return key not in self.terminal and now >= self.blocked_until.get(key, datetime.min.replace(tzinfo=timezone.utc))

    def failed(self, key: str, now: datetime) -> bool:
        """Return true on the second failure, when a terminal row is due."""
        count = self.failures.get(key, 0) + 1
        self.failures[key] = count
        if count >= 2:
            self.terminal.add(key)
            return True
        self.blocked_until[key] = now + timedelta(minutes=BACKOFF_MINUTES)
        return False


def latest_pending(rows: list[InterventionDecision]) -> list[InterventionDecision]:
    """Only the newest decision for a post can enter automatic verification."""
    latest = {}
    for row in sorted(rows, key=lambda item: _utc(item.decided_at), reverse=True):
        latest.setdefault((row.thread_id, row.post_uri), row)
    return [row for row in latest.values()
            if row.action == "needs_verification"
            and (row.report_jsonb or {}).get("policy_version") in (
                "live_policy_v3_evidence_gated", manual_intervention_mvp.POLICY_VERSION)]


async def ollama_responds(api_base: str) -> bool:
    """A bounded local readiness check; never called until the URL guard passes."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(api_base.rstrip("/") + "/api/tags")
            response.raise_for_status()
            return isinstance(response.json().get("models"), list)
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        return False


def _created_at(thread: RadarThread, post_uri: str) -> datetime | None:
    if post_uri == thread.representative_uri:
        return thread.representative_created_at
    member = next((item for item in (thread.members or []) if item.get("uri") == post_uri), None)
    return bluesky_source.parse_iso(member.get("created_at")) if member else None


def _pending_candidates(db, now: datetime) -> list[CandidateRow]:
    # Import at call time to avoid a router/service import cycle at app startup.
    from app.routers import radar

    rows = db.query(InterventionDecision).order_by(InterventionDecision.decided_at.desc()).all()
    threads = {str(item.id): item for item in db.query(RadarThread).all()}
    result = []
    for row in latest_pending(rows):
        thread = threads.get(row.thread_id)
        if thread is None:
            continue
        created = _created_at(thread, row.post_uri)
        if not within_day(created, now):
            continue
        claim, date, key, ambiguous = radar._verification_context(thread, str(thread.id), row.post_uri, created)
        result.append(CandidateRow(row, thread, created, key, ambiguous, claim, date))
    return result


def _write_decisions(db, items: list[CandidateRow], report: dict, trigger: str) -> int:
    """Apply one cached/fresh report to all matching posts, grouped by event and T."""
    from app.routers import radar

    groups = {}
    for item in items:
        groups.setdefault((str(item.thread.id), item.decision.checkpoint_minutes), []).append(item)
    used = {}
    written = 0
    for (thread_id, checkpoint), group in sorted(groups.items(), key=lambda pair: (pair[0][1], pair[0][0])):
        if thread_id not in used:
            used[thread_id] = radar._recent_intervened_post_uris(db, thread_id)
        already = used[thread_id]
        already_count = len(already)
        candidates = [intervention_policy.Candidate(item.decision.post_uri, thread_id, item.score,
                      report.get("credibility"), report.get("confidence")) for item in group]
        eligible = [candidate for candidate in candidates
                    if manual_intervention_mvp.eligible_for_selection(candidate, report)]
        selection = intervention_policy.select_for_checkpoint(
            eligible, checkpoint, already_count, intervention_model.TOTAL_BUDGET)
        cap = intervention_policy.released_cap(checkpoint, intervention_model.TOTAL_BUDGET)
        decision_report = {**report, "from_cache": trigger == "cache"}
        for item, candidate in zip(group, candidates):
            recommendation = manual_intervention_mvp.recommendation_from_selection(
                candidate, selection, decision_report, item.ambiguous, trigger)
            prior = item.decision.report_jsonb or {}
            new_report = {**prior, **recommendation, "source": "auto_verification", "auto": True,
                          "verification": report, "verification_cache_key": item.cache_key,
                          "is_ambiguous_cluster": item.ambiguous,
                          "released_cap": cap, "already_intervened_count": already_count}
            db.add(InterventionDecision(
                thread_id=thread_id, post_uri=item.decision.post_uri,
                checkpoint_minutes=checkpoint, action=recommendation["action"],
                confidence=float(recommendation.get("verification_confidence") or 0.0),
                reasoning=recommendation["reasoning"], report_jsonb=new_report))
            if recommendation["action"] in ("hard", "soft"):
                already.add(item.decision.post_uri)
            written += 1
    if written:
        db.commit()
    return written


async def auto_verify_tick(state: WorkerState, *, db_factory=None, probe=None, verifier=None,
                           flag: str | None = None, api_base: str | None = None,
                           now: datetime | None = None) -> dict:
    """One bounded round. All I/O dependencies are injectable for offline tests."""
    flag = os.getenv("AUTO_VERIFY_ENABLED") if flag is None else flag
    api_base = os.getenv("OLLAMA_API_BASE", "http://localhost:11434") if api_base is None else api_base
    if not enabled(flag, api_base):
        return {"status": "disabled", "new_checks": 0, "rows": 0}
    probe = probe or ollama_responds
    if not await probe(api_base):
        if not state.ollama_down_logged:
            print("[auto verification] local model unavailable", flush=True)
            state.ollama_down_logged = True
        return {"status": "ollama_unavailable", "new_checks": 0, "rows": 0}
    state.ollama_down_logged = False
    db_factory = db_factory or SessionLocal
    verifier = verifier or intervention_agent.run_batch_verification
    now = now or datetime.now(timezone.utc)
    db = db_factory()
    try:
        candidates = _pending_candidates(db, now)
        cached_by_key = {}
        fresh = []
        for item in candidates:
            if item.cache_key not in cached_by_key:
                cached_by_key[item.cache_key] = db.query(VerificationReport).filter_by(thread_id=item.cache_key).first()
            if cached_by_key[item.cache_key]:
                continue
            if state.can_try(item.cache_key, now):
                fresh.append(item)
        rows = 0
        for key, report_row in cached_by_key.items():
            if report_row:
                rows += _write_decisions(db, [item for item in candidates if item.cache_key == key],
                                         report_row.report_jsonb or {}, "cache")

        selected, next_cursor = choose_one(fresh, state.cursor)
        if selected is None:
            return {"status": "complete", "new_checks": 0, "rows": rows}
        state.cursor = next_cursor
        payload = [{"post_uri": selected.decision.post_uri, "cluster_thread_id": selected.cache_key,
                    "claim_text": selected.claim_text, "event_id": "radar",
                    "post_date": selected.post_date, "is_high_risk": True}]
        monitor.begin_check(str(selected.thread.id), selected.cache_key,
                            selected.decision.checkpoint_minutes, selected.score)
        try:
            batch = await verifier(db, payload, selected.decision.checkpoint_minutes)
            report = batch.get("results", {}).get(selected.cache_key)
        except Exception as error:
            print(f"[auto verification] check failed: {type(error).__name__}", flush=True)
            report = {"credibility": "agent_failure"}
        finally:
            monitor.end_check()
        if report and report.get("credibility") == "deferred_inflight":
            return {"status": "inflight", "new_checks": 1, "rows": rows}
        if not report or report.get("credibility") == "agent_failure":
            if state.failed(selected.cache_key, now):
                failed_report = {"credibility": "agent_failure", "confidence": None}
                rows += _write_decisions(db, [item for item in candidates if item.cache_key == selected.cache_key],
                                         failed_report, "auto")
            return {"status": "verification_failed", "new_checks": 1, "rows": rows}
        rows += _write_decisions(db, [item for item in candidates if item.cache_key == selected.cache_key],
                                 report, "cache" if report.get("from_cache") else "auto")
        if not report.get("from_cache"):
            monitor.checked_count += 1
        return {"status": "complete", "new_checks": 1, "rows": rows}
    finally:
        db.close()


async def run_auto_verification_forever() -> None:
    """Independent 180-second worker; it never runs during module import."""
    state = WorkerState()
    flag = os.getenv("AUTO_VERIFY_ENABLED")
    api_base = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
    if flag != "1":
        print("[auto verification] disabled", flush=True)
        return
    if not enabled(flag, api_base):
        print("[auto verification] disabled: local model address required", flush=True)
        return
    print("[auto verification] enabled", flush=True)
    monitor.enabled = True
    monitor.worker = state
    while True:
        monitor.begin_round()
        status = None
        try:
            status = (await auto_verify_tick(state, flag=flag, api_base=api_base))["status"]
        except Exception as error:
            print(f"[auto verification] tick failed: {type(error).__name__}", flush=True)
        monitor.finish_round(INTERVAL_SECONDS, status)
        await asyncio.sleep(INTERVAL_SECONDS)

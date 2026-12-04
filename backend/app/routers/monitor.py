from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.schema import InterventionDecision, RadarThread, VerificationReport
from app.routers import radar
from app.services import auto_verification, manual_intervention_mvp
from app.services.monitor_state import state

router = APIRouter()

WINDOW = timedelta(days=3)
MAX_EVENTS = 30
MAX_POSTS_PER_EVENT = 40
MAX_FEED = 20
LOCAL_SCORER = "bluesky_local_rf"


def _utc_text(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _post_key(thread_id: str, post_uri: str) -> str:
    return hashlib.sha256(f"{thread_id}|{post_uri}".encode("utf-8")).hexdigest()[:16]


def _short(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + "…"


def _score_of(row: InterventionDecision | None) -> float | None:
    report = (row.report_jsonb or {}) if row else {}
    if report.get("scorer_id") != LOCAL_SCORER or report.get("ranking_score") is None:
        return None
    return float(report["ranking_score"])


def _evidence(report: dict) -> list[dict]:
    items = report.get("evidence")
    if not isinstance(items, list):
        return []
    result = []
    for item in items:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            url = None
        result.append({"title": str(item.get("title") or url or "未命名來源"), "url": url,
                       "source": str(item.get("source") or ""), "stance": str(item.get("stance") or "")})
    return result


def _queue(db: Session, now: datetime) -> tuple[set[tuple[str, str]], set[str], set[str]]:
    posts: set[tuple[str, str]] = set()
    fresh: set[str] = set()
    held: set[str] = set()
    candidates = auto_verification._pending_candidates(db, now)
    keys = {item.cache_key for item in candidates}
    cached = {row.thread_id for row in db.query(VerificationReport.thread_id)
              .filter(VerificationReport.thread_id.in_(keys)).all()} if keys else set()
    for item in candidates:
        if item.cache_key not in cached and state.worker is not None and not state.worker.can_try(item.cache_key, now):
            held.add(item.cache_key)
            continue
        posts.add((str(item.thread.id), item.decision.post_uri))
        if item.cache_key not in cached:
            fresh.add(item.cache_key)
    return posts, fresh, held


def _describe(row: InterventionDecision | None, member: dict, cache_key: str, reports: dict,
              waiting: bool, held: bool) -> dict:
    current = state.current
    if current and current["cache_key"] == cache_key:
        return {"status": "verifying"}
    if row is None:
        reason = ("抓取時沒有回覆，背景排程目前不會評分。" if member.get("reply_count", 0) < 1
                  else "等待背景排程評分。")
        return {"status": "unscored", "reason": reason}
    stored = row.report_jsonb or {}
    if row.action == "deferred_not_scoreable":
        return {"status": "unscored", "reason": "評分時間點前沒有可觀察的回覆。"}
    if row.action != "dismiss" and stored.get("policy_version") != manual_intervention_mvp.POLICY_VERSION:
        return {"status": "legacy", "reason": "這是舊版規則留下的紀錄，不代表目前規則的查證結果。"}
    if row.action == "deferred_agent_failure":
        return {"status": "failed", "reason": "查證失敗，暫不建議限制。"}
    if row.action == "deferred_inflight":
        return {"status": "waiting", "reason": "當時有其他工作正在查證。"}
    if row.action == "needs_verification":
        if held:
            return {"status": "failed", "reason": "上次查證失敗，系統暫停重試這一筆。"}
        if waiting:
            return {"status": "queued"}
        return {"status": "waiting", "reason": "尚未查證，而且不在自動查證佇列中，例如發文已超過 24 小時。"}
    report = reports.get(cache_key)
    result = {"status": "checked", "action": row.action, "reasoning": row.reasoning,
              "trigger": stored.get("verification_trigger"), "checkedAt": _utc_text(row.decided_at)}
    if report is not None:
        data = report.report_jsonb or {}
        result.update({"credibility": data.get("credibility") or "unverified",
                       "confidence": float(data.get("confidence") or 0.0),
                       "summary": data.get("summary") or "", "evidence": _evidence(data),
                       "model": report.model_name, "reportAt": _utc_text(report.created_at)})
    return result


def build_snapshot(db: Session, now: datetime) -> dict:
    since = (now - WINDOW).replace(tzinfo=None)
    rows = (db.query(InterventionDecision).filter(InterventionDecision.decided_at >= since)
            .order_by(InterventionDecision.decided_at.desc()).all())
    latest: dict[tuple[str, str], InterventionDecision] = {}
    scored: dict[tuple[str, str], InterventionDecision] = {}
    activity: dict[str, datetime] = {}
    for row in rows:
        identity = (row.thread_id, row.post_uri)
        latest.setdefault(identity, row)
        activity.setdefault(row.thread_id, row.decided_at)
        if identity not in scored and _score_of(row) is not None:
            scored[identity] = row

    threads = {str(item.id): item for item in db.query(RadarThread).all() if str(item.id) in activity}
    waiting_posts, fresh_keys, held_keys = _queue(db, now)
    current = state.current
    if current:
        fresh_keys.discard(current["cache_key"])

    def priority(thread_id: str) -> tuple:
        return (bool(current and current["thread_id"] == thread_id),
                sum(1 for item in waiting_posts if item[0] == thread_id),
                activity[thread_id])

    chosen = sorted(threads, key=priority, reverse=True)[:MAX_EVENTS]

    wanted: dict[str, list[tuple[dict, str]]] = {}
    for thread_id in chosen:
        thread = threads[thread_id]
        members = {item["uri"]: item for item in (thread.members or []) if item.get("uri")}
        ordered = sorted(members.values(), key=lambda item: (
            (thread_id, item["uri"]) not in latest, -(item.get("reply_count", 0))))
        wanted[thread_id] = [(item, radar._claim_text_and_key(thread, thread_id, item["uri"])[1])
                             for item in ordered[:MAX_POSTS_PER_EVENT]]

    keys = {key for items in wanted.values() for _member, key in items}
    reports = {row.thread_id: row for row in db.query(VerificationReport)
               .filter(VerificationReport.thread_id.in_(keys)).all()} if keys else {}

    events, current_post, key_lookup = [], None, {}
    for thread_id in chosen:
        thread = threads[thread_id]
        posts = []
        for member, cache_key in wanted[thread_id]:
            identity = (thread_id, member["uri"])
            post_key = _post_key(thread_id, member["uri"])
            key_lookup[identity] = post_key
            score_row = scored.get(identity)
            entry = {"id": post_key, "text": _short(member.get("text", ""), 400),
                     "checkpoint": score_row.checkpoint_minutes if score_row else None,
                     "score": _score_of(score_row),
                     "replyCount": member.get("reply_count", 0),
                     **_describe(latest.get(identity), member, cache_key, reports,
                                 identity in waiting_posts, cache_key in held_keys)}
            posts.append(entry)
            if current and current["cache_key"] == cache_key and current_post is None:
                current_post = (thread_id, post_key)
        events.append({"id": thread_id, "title": _short(thread.representative_text, 60),
                       "ambiguous": radar._serialize(thread)["ambiguous"],
                       "memberCount": len(thread.members or []), "posts": posts})

    feed = []
    for row in rows:
        stored = row.report_jsonb or {}
        identity = (row.thread_id, row.post_uri)
        if (stored.get("policy_version") != manual_intervention_mvp.POLICY_VERSION
                or stored.get("verification_status") != "checked" or identity not in key_lookup):
            continue
        feed.append({"id": str(row.id), "at": _utc_text(row.decided_at), "eventId": row.thread_id,
                     "postId": key_lookup[identity], "checkpoint": row.checkpoint_minutes,
                     "score": _score_of(row), "trigger": stored.get("verification_trigger"), "action": row.action})
        if len(feed) >= MAX_FEED:
            break

    return {
        "serverTime": _utc_text(now),
        "worker": {
            "enabled": state.enabled,
            "modelAvailable": state.model_available,
            "current": None if current is None else {
                "eventId": current["thread_id"], "postId": current_post[1] if current_post else None,
                "checkpoint": current["checkpoint"], "score": current["score"],
                "startedAt": _utc_text(current["started_at"])},
            "lastRoundAt": _utc_text(state.last_round_at),
            "nextRoundAt": _utc_text(state.next_round_at),
        },
        "schedulerLastRunAt": _utc_text(state.scheduler_last_run_at),
        "queueCount": len(fresh_keys),
        "checkedCount": state.checked_count,
        "events": events,
        "feed": feed,
    }


@router.get("/api/radar/monitor")
def get_radar_monitor(db: Session = Depends(get_db)):
    return build_snapshot(db, datetime.now(timezone.utc))

"""Single-post LLM review and verification-cache helpers for live radar.

Background selection is deterministic in the radar router. The single-post
tool receives the local Bluesky ranking score at the current checkpoint only.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
from datetime import datetime, timedelta, timezone

import httpx
from sqlalchemy.orm import Session

import asyncio

from app.models.schema import InterventionDecision, VerificationReport
from app.services import intervention_policy
from app.services.intervention_model import CHECKPOINT_QUOTAS
from app.services import bluesky_local_runtime as local_live
from app.services.verification_agent import VERIFICATION_PROMPT_VERSION
from app.services.verification_agent import run_verification as _default_run_verification
from app.services.verification_inflight_lock import VerificationInFlightLock

OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3-vl:8b-instruct")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
# Ollama's default is to unload a model from GPU memory after 5 minutes
# idle. Confirmed directly (SSH + nvidia-smi on a RunPod pod) that a
# cold-loaded 14B model takes 30+ seconds just to read back into VRAM
# before any real generation starts, dwarfing actual inference time (a
# warm call to the same model took 14.6s end to end, vs 42.2s cold) --
# and repeated cold starts between test runs likely confounded earlier
# batch-size comparisons. Keeping the model loaded for the whole session
# avoids re-paying that cost on every call.
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
MAX_TOOL_ITERATIONS = 6
REQUEST_TIMEOUT = 120.0

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_rf_prediction",
            "description": (
                "Return the current checkpoint's uncalibrated Bluesky ranking score. "
                "It uses reply structure and source-post length, knows nothing about truth, "
                "and is comparable only with other posts at this same checkpoint. It is not "
                "a future reply count or a preventable reply count."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_verification_status",
            "description": (
                "Check whether the verification agent has already fact-checked this thread's claim, "
                "and if so what it found (credibility, confidence, summary). This is the ONLY source "
                "of content-truth information available to you -- the RF score knows nothing about "
                "it. Call this before deciding, since a thread already confirmed true or already "
                "debunked-and-flagged should weigh very differently than one nobody has looked at yet."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_budget_state",
            "description": (
                "Check how many intervention slots are already used at a given checkpoint tier in "
                "the last 24 hours, out of that tier's fixed quota. Use this before choosing "
                "escalate_now if you want to know whether there is still room, versus whether the "
                "queue for that tier is already saturated (in which case escalate_next_checkpoint may "
                "be more realistic than escalate_now)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "checkpoint_minutes": {
                        "type": "integer",
                        "description": "One of 10, 20, 30, 40, 50, 60 -- the tier to check quota usage for.",
                    }
                },
                "required": ["checkpoint_minutes"],
            },
        },
    },
]

SYSTEM_PROMPT = """You are reviewing one live social-media post for human attention. Use the verification status for content truth; the ranking model cannot determine whether a claim is true or false.

Tools:
- get_rf_prediction: the current checkpoint's uncalibrated ranking score, based on reply structure and source-post length. Compare it only with other posts at the same checkpoint. Different checkpoints use different models and their scores cannot be compared. The score is neither a future reply count nor a preventable reply count.
- get_verification_status: whether the claim has already been fact-checked, and what was found. A thread already confirmed true, or already debunked-and-flagged, needs very different handling than one nobody has looked at.
- get_budget_state: how saturated a checkpoint tier's escalate_now quota already is in the last 24h. Escalating when the tier is already full is less realistic than when there is clear room.

Process:
1. Read the supplied score for the current checkpoint, if scoreable.
2. Call get_verification_status. This should inform your decision.
3. If helpful, call get_budget_state before committing to escalate_now. get_rf_prediction can only repeat the current score.
4. Once you have enough to decide, stop calling tools and output your verdict.

Your final answer MUST be ONLY a single JSON object (no prose before or after, no markdown fences) with exactly this shape:
{
  "action": "escalate_now" | "escalate_next_checkpoint" | "hold" | "dismiss",
  "confidence": <number between 0 and 1>,
  "reasoning": "<2-4 sentences citing the actual tool results you saw -- ranking score, verification status, and budget state where relevant>",
  "checkpoints_reviewed": [<the checkpoint_minutes values you actually saw, as integers>]
}
"escalate_now" = act immediately; "escalate_next_checkpoint" = revisit at the next checkpoint; "hold" = keep tracking; "dismiss" = resolved or no actionable signal. Base this only on tool results actually seen. Never describe the ranking score as a count, truth judgment, or cross-checkpoint trend."""


def _extract_json(text: str) -> dict | None:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


async def _call_ollama(client: httpx.AsyncClient, messages: list[dict], use_tools: bool, tools: list[dict] | None = None) -> dict:
    payload = {
        "model": OLLAMA_MODEL, "stream": False, "messages": messages,
        "options": {"num_ctx": OLLAMA_NUM_CTX},
        "keep_alive": OLLAMA_KEEP_ALIVE,
    }
    if use_tools:
        payload["tools"] = tools if tools is not None else TOOLS
    response = await client.post(f"{OLLAMA_API_BASE}/api/chat", json=payload, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def _run_rf_tool(thread_json: dict, root_created_at, thread_age_minutes: float, checkpoint_minutes: int) -> dict:
    current = local_live.checkpoint_for_elapsed(thread_age_minutes * 60)
    if current is None:
        return {"scoreable": False, "reason": "No checkpoint has elapsed"}
    if checkpoint_minutes != current:
        return {"error": "Only the current checkpoint can be scored"}
    return local_live.score_thread(thread_json, root_created_at, current)


def _verify_cache_key(thread_id: str) -> str:
    # Must match app/routers/radar.py's _verify_cache_key exactly -- both
    # derive the same VerificationReport row for a given radar thread.
    # Duplicated rather than imported to avoid a radar.py <-> this module
    # circular import (radar.py calls into this module to run the agent).
    # VERIFICATION_PROMPT_VERSION folded in for the same reason as
    # verification_agent.py's own docstring on that constant explains --
    # bumping it invalidates every VerificationReport produced under a
    # since-fixed reasoning prompt, on both sides of this duplication.
    return "radar_" + hashlib.sha256(f"{VERIFICATION_PROMPT_VERSION}|{thread_id}".encode("utf-8")).hexdigest()[:24]


def _run_verification_status_tool(db: Session, thread_id: str) -> dict:
    """Deliberately has no bare "verified: true/false" boolean -- earlier
    it did, and testing (replaying this agent against PHEME's own
    ground-truth veracity labels) caught the small local LLM reading
    "verified: false" as "this has been verified TO BE false" and treating
    that as a reason to withhold intervention, exactly backwards from the
    intent (a confirmed-false rumour, i.e. confirmed misinformation, is the
    clearest case FOR escalating, not against it). "credibility" alone,
    using the same likely_true/disputed/likely_false/unverified vocabulary
    verification_agent.py already produces, has no such ambiguity.
    """
    report = db.query(VerificationReport).filter_by(thread_id=_verify_cache_key(thread_id)).first()
    if not report:
        return {"credibility": "unverified", "confidence": 0.0, "summary": "No verification has been run yet for this thread."}
    data = report.report_jsonb or {}
    return {
        "credibility": data.get("credibility") or "unverified",
        "confidence": data.get("confidence"),
        "summary": data.get("summary"),
    }


# Below this confidence, "likely_true" is treated as genuinely unresolved
# rather than confirmed -- a 0.55-confidence "likely_true" is closer to a
# guess than a finding, and should still be eligible for intervention like
# any other unverified thread.
CONFIRMED_TRUE_CONFIDENCE = 0.7


def is_confirmed_true(db: Session, thread_id: str) -> bool:
    """Hard, server-enforced gate: a thread confirmed true above
    CONFIRMED_TRUE_CONFIDENCE is never a valid intervention target, full
    stop -- this project only intervenes on rumours (PHEME's sense: claims
    that are unverified or contested at the time, which after checking may
    turn out false, disputed, or still unverified). This is deliberately
    NOT left to the LLM to honor as an instruction (an LLM can be wrong or
    ignore a system prompt); it's checked in plain Python before a
    candidate is even shown to the agent, so a confirmed-true thread can
    physically never consume one of the scarce intervention slots.
    """
    status = _run_verification_status_tool(db, thread_id)
    return status.get("credibility") == "likely_true" and (status.get("confidence") or 0) >= CONFIRMED_TRUE_CONFIDENCE


def _run_budget_state_tool(db: Session, checkpoint_minutes: int) -> dict:
    quota = CHECKPOINT_QUOTAS.get(checkpoint_minutes)
    if quota is None:
        return {"error": f"checkpoint_minutes must be one of {sorted(CHECKPOINT_QUOTAS)}."}
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    used = (
        db.query(InterventionDecision)
        .filter(
            InterventionDecision.checkpoint_minutes == checkpoint_minutes,
            InterventionDecision.action.in_(("escalate_now", "hard", "soft")),
            InterventionDecision.decided_at >= since,
        )
        .count()
    )
    return {
        "checkpoint_minutes": checkpoint_minutes,
        "quota": quota,
        "already_escalated_last_24h": used,
        "remaining": max(quota - used, 0),
    }


# Verification cache access remains available to the manual and review paths.
get_verification_status_for = _run_verification_status_tool


async def run_intervention_review(db: Session, thread_id: str, thread_json: dict, root_created_at,
                                  thread_age_minutes: float) -> dict:
    """Review one fetched raw thread; the caller persists the recommendation."""
    initial_checkpoint = local_live.checkpoint_for_elapsed(thread_age_minutes * 60)
    if initial_checkpoint is None:
        return {
            "action": "hold",
            "confidence": 0.0,
            "reasoning": "Thread is younger than the first checkpoint (10 minutes); no RF score is available yet.",
            "checkpoints_reviewed": [],
            "model": OLLAMA_MODEL,
            "tool_calls": [],
        }

    tool_call_log: list[dict] = []
    initial_result = _run_rf_tool(thread_json, root_created_at, thread_age_minutes, initial_checkpoint)
    tool_call_log.append({"name": "get_rf_prediction", "arguments": {}, "result": initial_result, "automatic": True})

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"This thread is currently {thread_age_minutes:.1f} minutes old.\n"
                f"Automatic get_rf_prediction result at checkpoint {initial_checkpoint} minutes:\n"
                f"{json.dumps(initial_result, ensure_ascii=False)}\n\n"
                "Call get_verification_status next. Optionally call get_budget_state before committing to "
                "escalate_now. Then give your final verdict."
            ),
        },
    ]

    async with httpx.AsyncClient() as client:
        final_content = None
        for _ in range(MAX_TOOL_ITERATIONS):
            result = await _call_ollama(client, messages, use_tools=True)
            message = result.get("message", {})
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                final_content = message.get("content", "")
                break
            messages.append({"role": "assistant", "content": message.get("content", ""), "tool_calls": tool_calls})

            for call in tool_calls:
                function = call.get("function", {})
                name = function.get("name", "")
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {}
                if name == "get_rf_prediction":
                    tool_result = initial_result
                elif name == "get_verification_status":
                    tool_result = _run_verification_status_tool(db, thread_id)
                elif name == "get_budget_state":
                    checkpoint_minutes = arguments.get("checkpoint_minutes")
                    if not isinstance(checkpoint_minutes, int):
                        tool_result = {"error": "checkpoint_minutes must be an integer."}
                    else:
                        tool_result = _run_budget_state_tool(db, checkpoint_minutes)
                else:
                    tool_result = {"error": f"Unknown tool '{name}'."}
                tool_call_log.append({"name": name, "arguments": arguments, "result": tool_result, "automatic": False})
                messages.append({"role": "tool", "content": json.dumps(tool_result, ensure_ascii=False)})
        else:
            messages.append({"role": "user", "content": "Stop calling tools now. Output only the final JSON verdict as specified, using the results already gathered."})
            result = await _call_ollama(client, messages, use_tools=False)
            final_content = result.get("message", {}).get("content", "")

    parsed = _extract_json(final_content or "") or {
        "action": "hold", "confidence": 0.0,
        "reasoning": "Agent did not return a parseable verdict.", "checkpoints_reviewed": [],
    }
    if parsed.get("action") not in {"escalate_now", "escalate_next_checkpoint", "hold", "dismiss"}:
        parsed["action"] = "hold"
    parsed["checkpoints_reviewed"] = [initial_checkpoint]
    parsed["model"] = OLLAMA_MODEL
    parsed["tool_calls"] = tool_call_log
    return parsed


# --- Batch evidence gathering (feeds intervention_policy.select_for_checkpoint) ---
# Scheduler selection is deterministic and reads cached evidence only.
# This helper remains for manual verification and existing cache workflows.

BATCH_VERIFICATION_SIZE = 6
MAX_VERIFICATION_RETRIES = 1

_CACHE_FIELDS = ("last_status", "last_checked_at_minutes", "next_check_due_minutes", "verification_attempts", "status_version", "resolved", "resolved_at_minutes")


def _load_cache_record(report_jsonb: dict | None) -> intervention_policy.CacheRecord:
    if not report_jsonb:
        return intervention_policy.CacheRecord()
    kwargs = {field: report_jsonb[field] for field in _CACHE_FIELDS if field in report_jsonb}
    return intervention_policy.CacheRecord(**kwargs)


def _dump_cache_record(record: intervention_policy.CacheRecord) -> dict:
    return {field: getattr(record, field) for field in _CACHE_FIELDS}


def persist_verification_check(
    db: Session, key: str, event_id: str, checkpoint_minutes: int, is_high_risk: bool, raw_report: dict,
) -> dict:
    """Apply intervention_policy's cooldown bookkeeping (record_check) to a
    just-completed REAL verification result and persist it -- the one place
    that turns a raw run_verification() report into what actually gets
    written to VerificationReport.report_jsonb.

    Both callers that trigger a real check (run_batch_verification's own
    inline write below, and radar.py's manual "查證這則貼文" /verify
    endpoint) must go through this, not a bare `existing.report_jsonb =
    report` overwrite -- a bare overwrite drops last_status/
    next_check_due_minutes/resolved (the fields _load_cache_record reads
    back), so the NEXT caller's needs_check() sees a record with no
    bookkeeping at all and treats it as never-checked, forcing yet another
    real (non-deterministic) LLM call even though a perfectly good, recent
    verdict already exists. That was silently turning "查證這則貼文" and
    "真實政策決策" into a ping-pong of repeated real checks that could each
    land on a different verdict -- looked like the two panels disagreeing,
    but was really one endpoint's write wiping the other's cache metadata.
    """
    existing = db.query(VerificationReport).filter_by(thread_id=key).first()
    record = _load_cache_record(existing.report_jsonb if existing else None)
    raw_credibility = raw_report.get("credibility") or "unverified"
    record = intervention_policy.record_check(record, checkpoint_minutes, raw_credibility, raw_report.get("confidence"), is_high_risk)
    report_jsonb = {**raw_report, "credibility": record.last_status, **_dump_cache_record(record)}
    _upsert_verification_report(db, key, event_id, OLLAMA_MODEL, report_jsonb)
    return report_jsonb


def _verify_fn_accepts_progress_id(verify_fn) -> bool:
    # Test/smoke stubs (see test_intervention_policy_smoke.py) are plain
    # `async def stub(db, key, event_id, claim_text, post_date)` callables
    # with no progress_id param and no **kwargs -- calling them with an
    # unexpected keyword would break every one of those. Only the real
    # verification_agent.run_verification (or a stub that opts in) gets it.
    try:
        return "progress_id" in inspect.signature(verify_fn).parameters
    except (TypeError, ValueError):
        return False


async def _call_verify_fn(verify_fn, db, key: str, event_id: str, claim_text: str, post_date: str | None, progress_id: str | None):
    if progress_id and _verify_fn_accepts_progress_id(verify_fn):
        return await verify_fn(db, key, event_id, claim_text, post_date, progress_id=progress_id)
    return await verify_fn(db, key, event_id, claim_text, post_date)


async def _verify_with_own_session(
    verify_fn,
    use_db: bool,
    key: str,
    event_id: str,
    claim_text: str,
    post_date: str | None,
    checkpoint_minutes: int,
    is_high_risk: bool,
    progress_id: str | None = None,
):
    """Real verification (verification_agent.run_verification) reads/writes
    the DB itself (search result caching -- see search_web/search_news/
    search_fact_checks). A SQLAlchemy Session is not safe to share across
    concurrently-running coroutines/tasks; each parallel verification here
    gets its OWN short-lived session, committed and closed independently,
    never the parent run_batch_verification's shared session. In DB mode the
    same child session holds the cross-process advisory lock from the final
    cache re-check through verification and the committed cache upsert. This
    closes the otherwise unavoidable call-finished/write-not-yet-visible
    race window.

    `use_db=False` (run_batch_verification's `db` argument was None --
    offline replay / smoke-test mode) skips session creation entirely and
    calls verify_fn(None, ...) -- must never open a real DB connection just
    because a caller passed a stub verify_fn and no db, or every "no DB
    needed" smoke test would silently start requiring Postgres.
    """
    if not use_db:
        return await _call_verify_fn(verify_fn, None, key, event_id, claim_text, post_date, progress_id)
    from app.database import engine
    # Pin the ORM Session to one explicitly-held Connection. The real
    # verifier commits search-cache rows during a long call; an engine-bound
    # Session may return its connection to the pool after such a commit even
    # though the Python Session object remains alive. PostgreSQL advisory
    # locks belong to the connection, so that would release/strand the lock
    # on a pooled connection and make the later unlock run elsewhere.
    connection = engine.connect()
    session = Session(bind=connection, autoflush=False)
    inflight_lock = VerificationInFlightLock(session, key)
    try:
        if not inflight_lock.try_acquire():
            return {"_inflight_deferred": True}

        # The parent checked the cache before this task acquired the lock.
        # Re-read it now: another scheduler may have completed and committed
        # while this task was waiting to run.
        existing = session.query(VerificationReport).filter_by(thread_id=key).first()
        record = _load_cache_record(existing.report_jsonb if existing else None)
        if not intervention_policy.needs_check(record, checkpoint_minutes):
            return {"_cache_filled_by_peer": True, "report_jsonb": existing.report_jsonb}

        result = await _call_verify_fn(verify_fn, session, key, event_id, claim_text, post_date, progress_id)
        raw_credibility = result.get("credibility") or "unverified"
        confidence = result.get("confidence")
        record = intervention_policy.record_check(
            record, checkpoint_minutes, raw_credibility, confidence, is_high_risk,
        )
        effective = record.last_status
        report_jsonb = {**result, "credibility": effective, **_dump_cache_record(record)}
        _upsert_verification_report(session, key, event_id, OLLAMA_MODEL, report_jsonb)
        return {
            "_persisted_under_lock": True,
            "report_jsonb": report_jsonb,
            "credibility": effective,
            "confidence": confidence,
            "summary": result.get("summary"),
            # Same trace fields as the other outcome shapes below -- without
            # these, run_batch_verification's own `outcome.get("tool_calls",
            # [])` fallback silently returns [] for every call that happens
            # to go through this locked path, even though `result` (and thus
            # report_jsonb) has them right there.
            "tool_calls": result.get("tool_calls", []),
            "queries_used": result.get("queries_used", []),
            "evidence": result.get("evidence", []),
            "model": result.get("model"),
        }
    except Exception:
        session.rollback()
        raise
    finally:
        try:
            inflight_lock.release()
        finally:
            try:
                session.close()
            finally:
                connection.close()


def _upsert_verification_report(db: Session, key: str, event_id: str, model_name: str, report_jsonb: dict) -> None:
    """Single atomic upsert (INSERT ... ON CONFLICT (thread_id) DO UPDATE)
    instead of a read-then-write query+add/update -- VerificationReport.
    thread_id is unique, so this is safe even if another process/session
    raced to insert the same key between this call's read and write (the
    read-then-write pattern this replaces was not actually atomic)."""
    from sqlalchemy.dialects.postgresql import insert as pg_insert
    stmt = pg_insert(VerificationReport).values(
        thread_id=key, event_id=event_id, model_name=model_name, report_jsonb=report_jsonb,
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=["thread_id"],
        set_={"report_jsonb": stmt.excluded.report_jsonb, "model_name": stmt.excluded.model_name},
    )
    db.execute(stmt)
    db.commit()


async def run_batch_verification(
    db: Session,
    candidates: list[dict],
    checkpoint_minutes: int,
    verify_fn=None,
    progress_id: str | None = None,
) -> dict:
    """Ensures each DISTINCT cluster_thread_id among `candidates` has
    fresh-enough evidence for scheduling, per the intervention_policy
    verification cache -- does NOT decide who gets an intervention slot,
    only "what does the evidence say right now". See intervention_policy.
    select_for_checkpoint for the deterministic selection step this feeds.

    `candidates`: [{post_uri, cluster_thread_id, claim_text, event_id,
    post_date, is_high_risk}]. Verification is per underlying story
    (cluster_thread_id), same convention as get_verification_status -- if
    multiple candidates in this call share a cluster_thread_id (independent
    posts about the same story due at the same checkpoint), that story is
    verified exactly ONCE, not once per post; the result is looked up by
    cluster_thread_id, not duplicated into a redundant call.

    `verify_fn`: injectable async callable(db, cache_key, event_id,
    claim_text, post_date) -> report dict, defaulting to
    verification_agent.run_verification. Exists purely so smoke tests can
    inject a fast deterministic stub instead of a real search+LLM call --
    each real call does live web searches and can take well over a minute.
    Each parallel call within a batch gets its own short-lived DB session
    (see _verify_with_own_session) -- this function's own `db` argument is
    never passed into a concurrently-running verify_fn call.

    `progress_id`: forwarded to verify_fn as a `progress_id=` kwarg (only
    when verify_fn's own signature accepts one -- see
    _verify_fn_accepts_progress_id, so injected test stubs are unaffected)
    ONLY when this call verifies exactly one distinct story, so a caller
    polling verification_progress.get(progress_id) sees that one story's
    tool calls live instead of several unrelated ones interleaved.

    Runs BATCH_VERIFICATION_SIZE unique clusters at a time, concurrently
    within a batch. A cluster whose call raises is retried, alone, up to
    MAX_VERIFICATION_RETRIES times. Still failing afterward is marked
    credibility="agent_failure" and is NEVER written to the cache as if it
    had been checked -- next_check_due is left untouched so a future call
    retries it for real, instead of silently treating a failure as a
    checked-and-unverified thread (which would wrongly suppress escalation
    for something that was never actually looked at). agent_failure must
    never be scored by intervention_policy.priority_for -- see
    select_for_checkpoint's hard exclusion.

    A cluster already being verified by another scheduler is returned as
    credibility="deferred_inflight". It is neither retried immediately nor
    mislabeled agent_failure, and no cache row is written by the losing task.

    Returns {"results": {cluster_thread_id: {credibility, confidence,
    summary, from_cache, tool_calls, queries_used, evidence, model}}} --
    tool_calls/queries_used/evidence/model are the same agent-trace fields
    run_verification produces (empty/None when there was nothing to show,
    e.g. deferred_inflight), carried through untrimmed so a caller can
    display what the agent actually did, not just its verdict.
    "agent_failures": [cluster_thread_id, ...],
    "inflight_deferred": [cluster_thread_id, ...],
    "checked_now": [cluster_thread_id, ...]}. credibility in results is
    already the EFFECTIVE (confidence-gated) status -- see
    intervention_policy.effective_credibility.
    """
    verify_fn = verify_fn or _default_run_verification
    results: dict[str, dict] = {}
    checked_now: list[str] = []
    inflight_deferred: list[str] = []
    record_by_key: dict[str, intervention_policy.CacheRecord] = {}

    # Dedupe by cluster_thread_id -- one representative candidate (first
    # occurrence) stands in for the whole cluster's claim_text/event_id/
    # post_date/is_high_risk when multiple posts share a story.
    unique_by_key: dict[str, dict] = {}
    for c in candidates:
        unique_by_key.setdefault(c["cluster_thread_id"], c)

    to_check = []
    for key, c in unique_by_key.items():
        existing = db.query(VerificationReport).filter_by(thread_id=key).first() if db is not None else None
        record = _load_cache_record(existing.report_jsonb if existing else None)
        record_by_key[key] = record
        if intervention_policy.needs_check(record, checkpoint_minutes):
            to_check.append(c)
        else:
            cached = existing.report_jsonb or {} if existing else {}
            results[key] = {
                "credibility": record.last_status or "unverified",
                "confidence": cached.get("confidence"),
                "summary": cached.get("summary"),
                "from_cache": True,
                # Carried through so a caller (e.g. the manual policy MVP endpoint)
                # can show what the agent actually did even on a cache hit --
                # previously trimmed away here even though report_jsonb already
                # had it, so the frontend had no way to display it at all.
                "tool_calls": cached.get("tool_calls", []),
                "queries_used": cached.get("queries_used", []),
                "evidence": cached.get("evidence", []),
                "model": cached.get("model"),
            }

    # Only forward progress_id when this batch verifies exactly one distinct
    # story -- with more than one, concurrent verify_fn calls would all
    # write into the SAME progress feed and interleave unrelated claims'
    # tool calls into one confusing stream. The manual single-post MVP
    # endpoint (run_batch_verification's only real caller that has a
    # meaningful progress_id to give) always calls with exactly one
    # candidate, so this never actually costs it anything.
    single_candidate_progress_id = progress_id if len(to_check) == 1 else None

    pending = list(to_check)
    for _attempt in range(MAX_VERIFICATION_RETRIES + 1):
        if not pending:
            break
        next_pending = []
        for i in range(0, len(pending), BATCH_VERIFICATION_SIZE):
            chunk = pending[i:i + BATCH_VERIFICATION_SIZE]
            outcomes = await asyncio.gather(
                *(
                    _verify_with_own_session(
                        verify_fn, db is not None, c["cluster_thread_id"],
                        c.get("event_id", "radar"), c["claim_text"],
                        c.get("post_date"), checkpoint_minutes,
                        c.get("is_high_risk", False),
                        progress_id=single_candidate_progress_id,
                    )
                    for c in chunk
                ),
                return_exceptions=True,
            )
            for c, outcome in zip(chunk, outcomes):
                key = c["cluster_thread_id"]
                if isinstance(outcome, Exception):
                    next_pending.append(c)
                    continue
                if outcome.get("_inflight_deferred"):
                    inflight_deferred.append(key)
                    results[key] = {
                        "credibility": "deferred_inflight", "confidence": None,
                        "summary": "Verification is already running in another scheduler; retry at a later checkpoint.",
                        "from_cache": False,
                    }
                    continue
                if outcome.get("_cache_filled_by_peer"):
                    cached = outcome["report_jsonb"] or {}
                    results[key] = {
                        "credibility": cached.get("credibility", "unverified"),
                        "confidence": cached.get("confidence"),
                        "summary": cached.get("summary"),
                        "from_cache": True,
                        "tool_calls": cached.get("tool_calls", []),
                        "queries_used": cached.get("queries_used", []),
                        "evidence": cached.get("evidence", []),
                        "model": cached.get("model"),
                    }
                    continue
                checked_now.append(key)
                if outcome.get("_persisted_under_lock"):
                    results[key] = {
                        "credibility": outcome["credibility"],
                        "confidence": outcome.get("confidence"),
                        "summary": outcome.get("summary"),
                        "from_cache": False,
                        "tool_calls": outcome.get("tool_calls", []),
                        "queries_used": outcome.get("queries_used", []),
                        "evidence": outcome.get("evidence", []),
                        "model": outcome.get("model"),
                    }
                    continue
                raw_credibility = outcome.get("credibility") or "unverified"
                confidence = outcome.get("confidence")
                record = intervention_policy.record_check(
                    record_by_key[key], checkpoint_minutes, raw_credibility, confidence, c.get("is_high_risk", False),
                )
                record_by_key[key] = record
                effective_credibility = record.last_status  # record_check already applied effective_credibility
                if db is not None:
                    report_jsonb = {**outcome, "credibility": effective_credibility, **_dump_cache_record(record)}
                    _upsert_verification_report(db, key, c.get("event_id", "radar"), OLLAMA_MODEL, report_jsonb)
                results[key] = {
                    "credibility": effective_credibility, "confidence": confidence, "summary": outcome.get("summary"),
                    "from_cache": False,
                    # Same rationale as the cache-hit branches above: this is
                    # the one path that just ran a real agent call, so it's
                    # the richest trace available -- must not be the one
                    # branch that drops it.
                    "tool_calls": outcome.get("tool_calls", []),
                    "queries_used": outcome.get("queries_used", []),
                    "evidence": outcome.get("evidence", []),
                    "model": outcome.get("model"),
                }
        pending = next_pending

    agent_failures = [c["cluster_thread_id"] for c in pending]
    for c in pending:
        key = c["cluster_thread_id"]
        results[key] = {
            "credibility": "agent_failure", "confidence": None,
            "summary": "Verification agent failed after retry; evidence unknown, not cached as checked.",
            "from_cache": False,
        }

    return {
        "results": results,
        "agent_failures": agent_failures,
        "inflight_deferred": inflight_deferred,
        "checked_now": checked_now,
    }

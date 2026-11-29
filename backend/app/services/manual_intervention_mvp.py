"""Pure decision formatting for the manually-triggered live-policy MVP.

The router performs I/O (live graph, RF, verification and persistence).  This
module only turns an already-computed SelectionResult into one auditable
recommendation.  Keeping this mapping pure lets the safety-critical cases be
tested without Bluesky, an LLM or a database.
"""
from __future__ import annotations

from app.services import intervention_policy

POLICY_VERSION = "live_policy_v3_evidence_gated"

ACTION_STRENGTH = {
    "hard": "75-100%",
    "soft": "10-25%",
    "none": "0%",
    "deferred_agent_failure": "0%",
    "deferred_inflight": "0%",
    "deferred_budget": "0%",
    "deferred_not_scoreable": "0%",
    "needs_verification": "0%",
    "insufficient_evidence": "0%",
}

SEARCH_TOOLS = frozenset({"search_web", "search_news", "search_fact_checks"})


def has_refuting_evidence(report: dict | None) -> bool:
    items = report.get("evidence") if isinstance(report, dict) else None
    return isinstance(items, list) and any(
        isinstance(item, dict) and item.get("stance") == "refutes"
        and isinstance(item.get("url"), str) and bool(item["url"].strip())
        for item in items
    )


def retrieval_empty(report: dict | None) -> bool:
    if not isinstance(report, dict):
        return False
    calls = report.get("tool_calls")
    searches = [call for call in calls if isinstance(call, dict)
                and call.get("name") in SEARCH_TOOLS] if isinstance(calls, list) else []
    return not searches or all(type(call.get("result_count")) in (int, float)
                               and call["result_count"] == 0 for call in searches)


def evidence_decision(candidate: intervention_policy.Candidate, report: dict | None) -> dict:
    """The one evidence gate used before ranking and when formatting a row."""
    effective = intervention_policy.effective_credibility(candidate.credibility, candidate.confidence)
    refuting = has_refuting_evidence(report)
    if candidate.credibility == "agent_failure":
        action, status = "deferred_agent_failure", "failed"
    elif candidate.credibility == "deferred_inflight":
        action, status = "deferred_inflight", "inflight"
    elif report is None:
        action, status = "needs_verification", "not_checked"
    elif effective == "likely_true":
        action, status = "none", "checked"
    elif effective in ("likely_false", "disputed") and refuting:
        action, status = "eligible", "checked"
    else:
        action, status = "insufficient_evidence", "checked"
    return {"gate_action": action, "verification_status": status,
            "has_refuting_evidence": refuting,
            "retrieval_empty": retrieval_empty(report),
            "effective_credibility": effective}


def eligible_for_selection(candidate: intervention_policy.Candidate, report: dict | None) -> bool:
    return evidence_decision(candidate, report)["gate_action"] == "eligible"


def recommendation_from_selection(
    candidate: intervention_policy.Candidate,
    selection: intervention_policy.SelectionResult,
    evidence: dict | None,
    is_ambiguous_cluster: bool = False,
    verification_trigger: str = "none",
) -> dict:
    """Format the shared evidence-gated recommendation for one live post."""
    uri = candidate.post_uri
    gate = evidence_decision(candidate, evidence)
    action = gate["gate_action"]
    if action == "deferred_agent_failure":
        reasoning = "查證失敗，暫不建議限制；可由人工重新查證。"
    elif action == "deferred_inflight":
        reasoning = "其他工作正在查證，暫不建議限制。"
    elif action == "needs_verification":
        reasoning = "尚未查證，等待查證後再決定是否建議限制。"
    elif action == "none":
        reasoning = "查證結果有足夠信心支持此主張，不建議限制。"
    elif action == "insufficient_evidence":
        reasoning = ("已查證，但搜尋沒有取得任何結果，暫不建議限制。" if gate["retrieval_empty"]
                     else "已查證，未找到足以建議限制的反面證據。")
    elif any(item.post_uri == uri for item in selection.selected):
        action = selection.tier_by_uri[uri]
        if action == "hard":
            reasoning = "查證報告引用了反面證據，且此貼文在已釋出配額內獲選；建議人工複核後採取較強限制。"
        else:
            reasoning = "查證結果有爭議且引用反面證據；候選依排序分數乘查證權重排列，在已釋出配額內建議可逆的輕度限制。"
    else:
        action = "deferred_budget"
        reasoning = "已有可引用的反面證據，但目前沒有已釋出的介入名額；稍後再評估。"

    if is_ambiguous_cluster and action == "hard":
        action = "soft"
        reasoning += " 此事件群組可能包含不同主張，降為輕度建議。"

    return {
        "policy_version": POLICY_VERSION,
        "action": action,
        "action_strength": ACTION_STRENGTH[action],
        "recommendation_only": True,
        "effective_credibility": gate["effective_credibility"],
        "verification_confidence": candidate.confidence,
        "evidence_summary": (evidence or {}).get("summary"),
        "verification_from_cache": bool((evidence or {}).get("from_cache")),
        "verification_status": gate["verification_status"],
        "has_refuting_evidence": gate["has_refuting_evidence"],
        "retrieval_empty": gate["retrieval_empty"],
        "verification_trigger": verification_trigger,
        "priority": selection.priority_by_uri.get(uri),
        "risk_weight": (
            intervention_policy.RISK_WEIGHTS.get(gate["effective_credibility"])
            if uri in selection.priority_by_uri else None
        ),
        "reasoning": reasoning,
    }

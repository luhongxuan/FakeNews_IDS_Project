from __future__ import annotations

from datetime import datetime, timedelta, timezone


class MonitorState:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.enabled = False
        self.model_available = True
        self.current: dict | None = None
        self.last_round_at: datetime | None = None
        self.next_round_at: datetime | None = None
        self.scheduler_last_run_at: datetime | None = None
        self.checked_count = 0
        self.worker = None

    def begin_check(self, thread_id: str, cache_key: str, checkpoint: int, score: float) -> None:
        self.current = {"thread_id": thread_id, "cache_key": cache_key, "checkpoint": checkpoint,
                        "score": score, "started_at": datetime.now(timezone.utc)}

    def end_check(self) -> None:
        self.current = None

    def begin_round(self) -> None:
        self.last_round_at = datetime.now(timezone.utc)
        self.next_round_at = None

    def finish_round(self, interval_seconds: int, status: str | None) -> None:
        self.model_available = status != "ollama_unavailable"
        self.next_round_at = datetime.now(timezone.utc) + timedelta(seconds=interval_seconds)

    def scheduler_ran(self) -> None:
        self.scheduler_last_run_at = datetime.now(timezone.utc)


state = MonitorState()

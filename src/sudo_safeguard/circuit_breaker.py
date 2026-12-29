"""Thread-safe per-(user, tty) session circuit breaker for sudo-safeguard v1.1.

Prevents brute-force probing or rapid repeated privilege-escalation attempts
by temporarily suspending auto-approval for a (user, tty) session after repeated
DENY verdicts. Dry-run evaluations never mutate live breaker state.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

DEFAULT_CIRCUIT_BREAKER_ENABLED = True
DEFAULT_CONSECUTIVE_DENIES = 3
DEFAULT_WINDOW_DENIES = 10
DEFAULT_WINDOW_SECONDS = 600.0
DEFAULT_COOLDOWN_SECONDS = 300.0
DEFAULT_LOG_COALESCE_SECONDS = 30.0
_MAX_TRACKED_SESSIONS = 2048


@dataclass
class _SessionState:
    consecutive_denies: int = 0
    deny_timestamps: deque[float] = field(default_factory=deque)
    tripped_until: float = 0.0
    trip_reason: str = ""
    trip_count: int = 0
    last_activity: float = 0.0
    last_breaker_log_ts: float = -1.0
    suppressed_breaker_logs: int = 0


class SessionCircuitBreaker:
    """Thread-safe per-(user, tty or 'notty') session circuit breaker."""

    def __init__(
        self,
        policy: dict[str, Any] | None = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        cfg = policy or {}
        self.enabled: bool = bool(cfg.get("circuit_breaker_enabled", DEFAULT_CIRCUIT_BREAKER_ENABLED))
        self.consecutive_denies: int = int(
            cfg.get("circuit_breaker_consecutive_denies", DEFAULT_CONSECUTIVE_DENIES)
        )
        self.window_denies: int = int(cfg.get("circuit_breaker_window_denies", DEFAULT_WINDOW_DENIES))
        self.window_seconds: float = float(
            cfg.get("circuit_breaker_window_seconds", DEFAULT_WINDOW_SECONDS)
        )
        self.cooldown_seconds: float = float(
            cfg.get("circuit_breaker_cooldown_seconds", DEFAULT_COOLDOWN_SECONDS)
        )
        self.log_coalesce_seconds: float = float(
            cfg.get("circuit_breaker_log_coalesce_seconds", DEFAULT_LOG_COALESCE_SECONDS)
        )
        self._clock: Callable[[], float] = clock or time.monotonic
        self._lock = threading.Lock()
        self._sessions: dict[tuple[str, str], _SessionState] = {}

    @staticmethod
    def session_key(user: str, tty: str) -> tuple[str, str]:
        return (str(user or ""), str(tty or "").strip() or "notty")

    def _prune_window(self, state: _SessionState, now: float) -> None:
        cutoff = now - self.window_seconds
        while state.deny_timestamps and state.deny_timestamps[0] <= cutoff:
            state.deny_timestamps.popleft()

    def _evict_stale_locked(self, now: float) -> None:
        if len(self._sessions) <= _MAX_TRACKED_SESSIONS:
            return
        stale_cutoff = now - max(self.window_seconds, self.cooldown_seconds)
        stale_keys = [
            k
            for k, st in self._sessions.items()
            if st.tripped_until <= now and st.last_activity < stale_cutoff
        ]
        for k in stale_keys:
            self._sessions.pop(k, None)

    def check(self, user: str, tty: str, *, dry_run: bool = False) -> dict[str, Any] | None:
        """Return a Stage circuit_breaker DENY verdict if session is tripped, else None."""
        if not self.enabled:
            return None

        key = self.session_key(user, tty)
        with self._lock:
            state = self._sessions.get(key)
            if state is None or state.tripped_until <= 0.0:
                return None

            now = self._clock()
            if now < state.tripped_until:
                remaining = max(1, int(math.ceil(state.tripped_until - now)))
                return {
                    "verdict": "DENY",
                    "risk": "critical",
                    "reason": (
                        f"Session circuit breaker active for ({key[0]}, {key[1]}) "
                        f"({state.trip_reason}; {remaining}s remaining); manual password required."
                    ),
                    "source": "circuit-breaker",
                    "stage": "circuit_breaker",
                    "cooldown_remaining_seconds": remaining,
                }

            # Cooldown expired: auto-recover (avoid mutating state on dry_run)
            if not dry_run:
                state.tripped_until = 0.0
                state.trip_reason = ""
                state.consecutive_denies = 0
                state.last_breaker_log_ts = -1.0
                state.suppressed_breaker_logs = 0
                self._prune_window(state, now)
            return None

    def should_log_breaker_hit(
        self,
        user: str,
        tty: str,
        *,
        dry_run: bool = False,
    ) -> tuple[bool, int]:
        """Rate-limit repeated circuit_breaker DENY audit log entries per (user, tty).

        Returns `(should_log, suppressed_count)` where `suppressed_count` is the number of
        previously coalesced breaker hits since the last logged breaker entry for this session.
        Dry-run evaluations never mutate state and are always logged.
        """
        if dry_run or self.log_coalesce_seconds <= 0.0:
            return True, 0

        key = self.session_key(user, tty)
        with self._lock:
            now = self._clock()
            state = self._sessions.get(key)
            if state is None:
                return True, 0
            if state.last_breaker_log_ts < 0.0 or (now - state.last_breaker_log_ts) >= self.log_coalesce_seconds:
                suppressed = state.suppressed_breaker_logs
                state.suppressed_breaker_logs = 0
                state.last_breaker_log_ts = now
                return True, suppressed
            state.suppressed_breaker_logs += 1
            return False, 0

    def record_decision(
        self,
        user: str,
        tty: str,
        verdict: str,
        *,
        dry_run: bool = False,
        stage: str = "",
    ) -> bool:
        """Record a live verdict for `(user, tty)`. Returns True if this event tripped the breaker."""
        if not self.enabled or dry_run:
            return False
        if stage == "circuit_breaker":
            return False

        key = self.session_key(user, tty)
        with self._lock:
            now = self._clock()
            state = self._sessions.get(key)
            if state is None:
                self._evict_stale_locked(now)
                state = _SessionState()
                self._sessions[key] = state

            # If an old trip had expired before this event, clear it first
            if state.tripped_until > 0.0 and now >= state.tripped_until:
                state.tripped_until = 0.0
                state.trip_reason = ""
                state.consecutive_denies = 0
                state.last_breaker_log_ts = -1.0
                state.suppressed_breaker_logs = 0

            state.last_activity = now
            self._prune_window(state, now)

            v = str(verdict).upper()
            if v == "DENY":
                state.consecutive_denies += 1
                state.deny_timestamps.append(now)
                if state.consecutive_denies >= self.consecutive_denies:
                    state.tripped_until = now + self.cooldown_seconds
                    state.trip_reason = f"{state.consecutive_denies} consecutive denies"
                    state.trip_count += 1
                    return True
                if len(state.deny_timestamps) >= self.window_denies:
                    state.tripped_until = now + self.cooldown_seconds
                    state.trip_reason = (
                        f"{len(state.deny_timestamps)} denies in {int(self.window_seconds)}s window"
                    )
                    state.trip_count += 1
                    return True
            elif v == "ALLOW":
                state.consecutive_denies = 0

            return False

    def reset(self, user: str | None = None, tty: str | None = None) -> int:
        """Manually reset circuit breaker state for a specific session, user, or all sessions."""
        with self._lock:
            if user is None and tty is None:
                count = len(self._sessions)
                self._sessions.clear()
                return count

            norm_tty = (str(tty).strip() or "notty") if tty is not None else None
            to_delete = [
                k
                for k in self._sessions
                if (user is None or k[0] == user) and (norm_tty is None or k[1] == norm_tty)
            ]
            for k in to_delete:
                self._sessions.pop(k, None)
            return len(to_delete)

    def status(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of currently tripped sessions."""
        with self._lock:
            now = self._clock()
            tripped: list[dict[str, Any]] = []
            for (u, t), st in self._sessions.items():
                if st.tripped_until > now:
                    tripped.append({
                        "user": u,
                        "tty": t,
                        "reason": st.trip_reason,
                        "cooldown_remaining_seconds": max(1, int(math.ceil(st.tripped_until - now))),
                        "trip_count": st.trip_count,
                    })
            return {
                "enabled": self.enabled,
                "consecutive_denies_threshold": self.consecutive_denies,
                "window_denies_threshold": self.window_denies,
                "window_seconds": self.window_seconds,
                "cooldown_seconds": self.cooldown_seconds,
                "log_coalesce_seconds": self.log_coalesce_seconds,
                "active_tripped_count": len(tripped),
                "active_tripped": tripped,
            }

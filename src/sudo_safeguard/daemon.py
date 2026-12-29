"""Isolated Unix-socket decision daemon for sudo-safeguard v1.1.

Security controls:
  - Startup SHA-256 verification of ONNX/tokenizer/calibration/GGUF artifacts (fail-closed)
  - SO_PEERCRED Unix socket peer UID verification (uid 0 only by default)
  - Restrictive umask before socket bind + bounded payload size (256 KiB) + concurrency limit
  - Strict v1 schema validation (`schema_version: 1`)
  - Stage 0 deterministic self-protection -> Stage 0.5 Bash AST & write-sink guard
    -> Per-(user, tty) session circuit breaker -> Subordinate declarative policy rules
    -> Stage 1 calibrated ModernBERT ONNX (CRC) -> Stage 2 Qwen GGUF
  - Tamper-evident SHA-256 hash-chained audit log
"""

from __future__ import annotations

import json
import os
import signal
import socket
import struct
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sudo_safeguard.ast_guard import check_ast_guard
from sudo_safeguard.audit_log import HashChainedAuditLog
from sudo_safeguard.auditor import LlamaSupervisor
from sudo_safeguard.circuit_breaker import SessionCircuitBreaker
from sudo_safeguard.human_context import build_human_context
from sudo_safeguard.policy import (
    DEFAULT_LOG_PATH,
    DEFAULT_POLICY_PATH,
    DEFAULT_SOCKET_PATH,
    evaluate_policy_rules,
    load_policy,
    verify_artifacts,
)
from sudo_safeguard.router import ModernBertRouter
from sudo_safeguard.schema import (
    MAX_PAYLOAD_BYTES,
    SCHEMA_VERSION,
    SchemaValidationError,
    validate_request,
)
from sudo_safeguard.self_protect import check_self_protection

# Force CPU-only execution before loading any ML libraries
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")

DEFAULT_ALLOWED_PEER_UIDS: frozenset[int] = frozenset({0})
DEFAULT_MAX_CONCURRENCY = 32


class PayloadTooLargeError(ValueError):
    """Raised when an incoming IPC message exceeds MAX_PAYLOAD_BYTES."""


def get_peer_credentials(conn: socket.socket) -> tuple[int, int, int]:
    """Read (pid, uid, gid) of a connected AF_UNIX client via SO_PEERCRED."""
    raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    pid, uid, gid = struct.unpack("3i", raw)
    return pid, uid, gid


def verify_peer_credentials(
    conn: socket.socket,
    allowed_uids: frozenset[int] = DEFAULT_ALLOWED_PEER_UIDS,
) -> tuple[int, int, int]:
    """Verify Unix socket peer UID is authorized; raise PermissionError otherwise."""
    pid, uid, gid = get_peer_credentials(conn)
    if uid not in allowed_uids:
        raise PermissionError(
            f"Unauthorized socket peer uid={uid} pid={pid} gid={gid} (allowed={sorted(allowed_uids)})"
        )
    return pid, uid, gid


def read_framed_line(
    conn: socket.socket,
    max_bytes: int = MAX_PAYLOAD_BYTES,
    timeout: float = 5.0,
) -> bytes:
    """Read a single newline-delimited IPC message with strict byte cap and total monotonic deadline."""
    chunks: list[bytes] = []
    total = 0
    deadline = time.monotonic() + timeout
    while True:
        remaining_time = deadline - time.monotonic()
        if remaining_time <= 0.0:
            raise TimeoutError("IPC request read deadline exceeded")
        conn.settimeout(remaining_time)
        remaining_bytes = (max_bytes + 1) - total
        chunk = conn.recv(min(65536, remaining_bytes))
        if not chunk:
            break
        nl_idx = chunk.find(b"\n")
        if nl_idx != -1:
            part = chunk[:nl_idx]
            if total + len(part) > max_bytes:
                raise PayloadTooLargeError(f"IPC payload exceeded {max_bytes} bytes")
            chunks.append(part)
            return b"".join(chunks)
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLargeError(f"IPC payload exceeded {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def _send_json_line(conn: socket.socket, obj: dict[str, Any]) -> None:
    conn.sendall((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))


class SudoGuardDaemon:
    """Core sudo-safeguard Unix-socket server with defense-in-depth pipeline."""

    def __init__(
        self,
        policy: dict[str, Any],
        router: ModernBertRouter,
        supervisor: LlamaSupervisor,
        audit_log: HashChainedAuditLog,
        socket_path: Path = DEFAULT_SOCKET_PATH,
        allowed_uids: frozenset[int] = DEFAULT_ALLOWED_PEER_UIDS,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        verified_artifacts: dict[str, str] | None = None,
        read_timeout: float = 5.0,
        circuit_breaker: SessionCircuitBreaker | None = None,
    ) -> None:
        self.policy = policy
        self.router = router
        self.supervisor = supervisor
        self.audit_log = audit_log
        self.socket_path = Path(socket_path)
        self.allowed_uids = allowed_uids
        self.verified_artifacts = verified_artifacts or {}
        self.read_timeout = read_timeout
        self.circuit_breaker = circuit_breaker or SessionCircuitBreaker(policy)
        self._sem = threading.BoundedSemaphore(value=max_concurrency)
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._srv: socket.socket | None = None

    def evaluate_request(self, req: dict[str, Any]) -> dict[str, Any]:
        """Run Stage 0 -> Stage 0.5 -> Circuit Breaker -> Policy Rules -> Stage 1 -> Stage 2."""
        start = time.monotonic()
        mode = str(self.policy.get("mode", "enforce"))
        dry_run = bool(req.get("dry_run", False))
        user = str(req.get("user", ""))
        tty = str(req.get("tty", ""))
        sys1_info: dict[str, Any] | None = None

        # Stage 0: Immutable deterministic self-protection & security hard-blocks
        decision = check_self_protection(req, self.policy, include_ast=False)

        # Stage 0.5: Immutable deterministic Bash AST decomposer, write-sink & dataflow guard
        if decision is None:
            decision = check_ast_guard(req, self.policy)

        # Session Circuit Breaker: blocks auto-approval when tripped (strictly before policy_rules & ML)
        if decision is None:
            decision = self.circuit_breaker.check(user, tty, dry_run=dry_run)

        # Declarative operator policy rules (strictly subordinate to Stage 0, Stage 0.5, and Circuit Breaker)
        if decision is None:
            decision = evaluate_policy_rules(req, self.policy)

        # Stage 1: Calibrated ModernBERT fast router (CRC / legacy thresholds)
        if decision is None:
            decision, sys1_info = self.router.evaluate(req)

        # Stage 2: Distilled Qwen auditor (escalated/uncertain commands)
        if decision is None:
            try:
                decision = self.supervisor.evaluate(req)
            except Exception as exc:
                decision = {
                    "verdict": "WARN",
                    "risk": "high",
                    "reason": f"sudo-safeguard LLM error ({type(exc).__name__}); falling back to password.",
                    "source": "error-fail-closed",
                    "stage": "error",
                }

        # Update live circuit breaker state (never mutated by dry-run requests)
        breaker_tripped = self.circuit_breaker.record_decision(
            user,
            tty,
            decision["verdict"],
            dry_run=dry_run,
            stage=str(decision.get("stage", "")),
        )

        latency_ms = int((time.monotonic() - start) * 1000)

        if dry_run:
            action = "dry_run"
        elif mode == "shadow":
            action = "shadow_fallback"
        elif decision["verdict"] == "ALLOW":
            action = "approve"
        else:
            action = "require_password"

        result: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "verdict": decision["verdict"],
            "risk": decision["risk"],
            "reason": decision["reason"],
            "source": decision["source"],
            "stage": decision.get("stage", "unknown"),
            "mode": mode,
            "action": action,
            "latency_ms": latency_ms,
        }
        if sys1_info is not None:
            result["sys1"] = sys1_info
        if breaker_tripped:
            result["circuit_breaker_tripped"] = True
        if "cooldown_remaining_seconds" in decision:
            result["cooldown_remaining_seconds"] = decision["cooldown_remaining_seconds"]
        if "rule_name" in decision:
            result["policy_rule"] = decision["rule_name"]

        # Attach structured, sanitized human-approval context (origin, consequences, risk chips, summary hash)
        # whenever a command requires manual password confirmation (or is flagged in dry-run/shadow mode)
        if result["verdict"] != "ALLOW":
            result["human_context"] = build_human_context(req, result)

        # Coalesce rapid repeated circuit_breaker DENY log entries (never suppresses ALLOW or other stages)
        should_write_audit = True
        suppressed_breaker_logs = 0
        if result["stage"] == "circuit_breaker" and result["verdict"] == "DENY" and not dry_run:
            should_write_audit, suppressed_breaker_logs = self.circuit_breaker.should_log_breaker_hit(
                user, tty, dry_run=dry_run
            )
            if not should_write_audit:
                result["log_coalesced"] = True

        if should_write_audit:
            audit_entry: dict[str, Any] = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "request_id": req.get("request_id") or uuid.uuid4().hex[:12],
                "user": req.get("user", ""),
                "target_user": req.get("target_user", "root"),
                "sudo_flags": req.get("sudo_flags", []),
                "env_overrides": req.get("env_overrides", []),
                "sudo_argv": req.get("sudo_argv", []),
                "target_argv": req.get("target_argv", []),
                "resolved_binary": req.get("resolved_binary", ""),
                "cwd": req.get("cwd", ""),
                "tty": req.get("tty", ""),
                "stdin_is_pipe": bool(req.get("stdin_is_pipe", False)),
                "ancestry": req.get("ancestry", []),
                "scripts_inspected": [
                    {
                        "path": s.get("path", ""),
                        "sha256": s.get("sha256", ""),
                        "mode": s.get("mode", ""),
                        "owner_uid": s.get("owner_uid", -1),
                        "world_writable": bool(s.get("world_writable", False)),
                        "is_symlink": bool(s.get("is_symlink", False)),
                    }
                    for s in req.get("script_snippets", [])
                ],
                "dry_run": dry_run,
                **result,
            }
            if suppressed_breaker_logs > 0:
                audit_entry["coalesced_suppressed_count"] = suppressed_breaker_logs
            try:
                self.audit_log.append(audit_entry)
            except Exception as exc:
                print(f"[sudo-safeguardd] audit log write failed (failing closed): {exc}", file=sys.stderr, flush=True)
                # Fail closed so no command is ever auto-approved without an audit record
                result["verdict"] = "WARN"
                result["risk"] = "high"
                result["reason"] = "Audit log write failed; password required."
                result["source"] = "audit-log-fail-closed"
                result["stage"] = "audit_error"
                result["action"] = "dry_run" if dry_run else "require_password"

        return result

    def handle_client(self, conn: socket.socket) -> None:
        acquired = False
        try:
            conn.settimeout(5.0)

            # 1. Verify Unix socket peer UID via SO_PEERCRED before reading untrusted bytes
            try:
                verify_peer_credentials(conn, self.allowed_uids)
            except PermissionError as exc:
                print(f"[sudo-safeguardd] rejected peer: {exc}", file=sys.stderr, flush=True)
                _send_json_line(conn, {
                    "schema_version": SCHEMA_VERSION,
                    "verdict": "DENY",
                    "risk": "critical",
                    "reason": "Unauthorized socket peer UID.",
                    "source": "peercred-reject",
                    "stage": "auth",
                    "action": "require_password",
                })
                return

            # 2. Enforce concurrency cap
            acquired = self._sem.acquire(blocking=False)
            if not acquired:
                _send_json_line(conn, {
                    "schema_version": SCHEMA_VERSION,
                    "verdict": "WARN",
                    "risk": "high",
                    "reason": "Daemon concurrency limit reached; password required.",
                    "source": "overload-fail-closed",
                    "stage": "overload",
                    "action": "require_password",
                })
                return

            # 3. Read size-capped IPC line under a strict total monotonic deadline
            try:
                raw_line = read_framed_line(
                    conn,
                    max_bytes=MAX_PAYLOAD_BYTES,
                    timeout=self.read_timeout,
                )
            except PayloadTooLargeError as exc:
                conn.settimeout(2.0)
                _send_json_line(conn, {
                    "schema_version": SCHEMA_VERSION,
                    "verdict": "DENY",
                    "risk": "high",
                    "reason": str(exc),
                    "source": "size-limit-reject",
                    "stage": "validation",
                    "action": "require_password",
                })
                return
            except TimeoutError:
                conn.settimeout(2.0)
                _send_json_line(conn, {
                    "schema_version": SCHEMA_VERSION,
                    "verdict": "WARN",
                    "risk": "high",
                    "reason": "IPC read deadline exceeded; password required.",
                    "source": "timeout-fail-closed",
                    "stage": "timeout",
                    "action": "require_password",
                })
                return

            conn.settimeout(5.0)

            if not raw_line:
                return

            try:
                raw_obj = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                _send_json_line(conn, {
                    "schema_version": SCHEMA_VERSION,
                    "verdict": "WARN",
                    "risk": "high",
                    "reason": f"Malformed JSON request ({type(exc).__name__}); password required.",
                    "source": "schema-reject",
                    "stage": "validation",
                    "action": "require_password",
                })
                return

            # 4. Control messages (ping / circuit breaker manual reset — peer UID already verified)
            if isinstance(raw_obj, dict) and raw_obj.get("action") == "ping":
                _send_json_line(conn, {
                    "ok": True,
                    "schema_version": SCHEMA_VERSION,
                    "mode": self.policy.get("mode", "enforce"),
                    "sys1_ready": self.router.ready,
                    "sys1_model_file": self.router.model_file,
                    "sys1_calibration_method": self.router.calibration_method,
                    "sys1_conformal_alpha": self.router.conformal_alpha,
                    "sys1_thresholds": {
                        "t_allow": self.router.t_allow,
                        "t_deny": self.router.t_deny,
                    },
                    "circuit_breaker": self.circuit_breaker.status(),
                    "model": self.policy.get("model_alias"),
                    "ready": self.supervisor.ready,
                    "verified_artifacts": len(self.verified_artifacts),
                })
                return

            if isinstance(raw_obj, dict) and raw_obj.get("action") == "reset_circuit_breaker":
                raw_user = raw_obj.get("user")
                raw_tty = raw_obj.get("tty")
                user_filter = str(raw_user) if isinstance(raw_user, str) and raw_user else None
                tty_filter = str(raw_tty) if isinstance(raw_tty, str) and raw_tty else None
                cleared = self.circuit_breaker.reset(user=user_filter, tty=tty_filter)
                _send_json_line(conn, {
                    "ok": True,
                    "cleared_sessions": cleared,
                    "circuit_breaker": self.circuit_breaker.status(),
                })
                return

            # 5. Strict v1.0 request schema validation
            try:
                req = validate_request(raw_obj)
            except SchemaValidationError as exc:
                _send_json_line(conn, {
                    "schema_version": SCHEMA_VERSION,
                    "verdict": "WARN",
                    "risk": "high",
                    "reason": f"Invalid request schema: {exc}",
                    "source": "schema-reject",
                    "stage": "validation",
                    "action": "require_password",
                })
                return

            result = self.evaluate_request(req)
            _send_json_line(conn, result)
        except Exception as exc:
            print(f"[sudo-safeguardd] client error: {exc}", file=sys.stderr, flush=True)
            try:
                _send_json_line(conn, {
                    "schema_version": SCHEMA_VERSION,
                    "verdict": "WARN",
                    "risk": "high",
                    "reason": "Internal daemon error; falling back to password.",
                    "source": "error-fail-closed",
                    "stage": "error",
                    "action": "require_password",
                })
            except Exception:
                pass
        finally:
            if acquired:
                self._sem.release()
            try:
                conn.close()
            except OSError:
                pass

    def bind_socket(self) -> socket.socket:
        """Bind Unix domain socket with restrictive umask (zero world-accessible race window)."""
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists():
            self.socket_path.unlink()

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o077)
        try:
            srv.bind(str(self.socket_path))
            os.chmod(self.socket_path, 0o660)
        finally:
            os.umask(old_umask)
        srv.listen(32)
        srv.settimeout(0.5)
        self._srv = srv
        self._ready_event.set()
        return srv

    def wait_until_ready(self, timeout: float = 5.0) -> bool:
        """Wait until the Unix socket is bound AND listening."""
        return self._ready_event.wait(timeout)

    def stop(self) -> None:
        self._stop_event.set()
        if self._srv is not None:
            try:
                self._srv.close()
            except OSError:
                pass

    def serve_forever(self) -> None:
        srv = self.bind_socket()
        print(
            f"[sudo-safeguardd] listening on {self.socket_path} "
            f"(mode={self.policy.get('mode')}, sys1={self.router.ready}, "
            f"sys2={self.policy.get('model_alias')}, verified_artifacts={len(self.verified_artifacts)})",
            flush=True,
        )
        try:
            while not self._stop_event.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                t = threading.Thread(target=self.handle_client, args=(conn,), daemon=True)
                t.start()
        finally:
            try:
                srv.close()
            except OSError:
                pass
            if self.socket_path.exists():
                try:
                    self.socket_path.unlink()
                except OSError:
                    pass


def main() -> int:
    policy_path = Path(os.environ.get("SUDO_SAFEGUARD_POLICY", str(DEFAULT_POLICY_PATH)))
    socket_path = Path(os.environ.get("SUDO_SAFEGUARD_SOCKET", str(DEFAULT_SOCKET_PATH)))

    try:
        policy = load_policy(policy_path)
        verified = verify_artifacts(policy)
        if verified:
            print(
                f"[sudo-safeguardd] verified SHA-256 checksums for {len(verified)} runtime artifacts",
                flush=True,
            )
    except Exception as exc:
        print(f"[sudo-safeguardd] FATAL startup verification failed (fail-closed): {exc}", file=sys.stderr, flush=True)
        return 1

    log_path = Path(os.environ.get("SUDO_SAFEGUARD_LOG", str(policy.get("audit_log_path", DEFAULT_LOG_PATH))))
    audit_log = HashChainedAuditLog(log_path)
    router = ModernBertRouter(policy)
    supervisor = LlamaSupervisor(policy)
    daemon = SudoGuardDaemon(
        policy=policy,
        router=router,
        supervisor=supervisor,
        audit_log=audit_log,
        socket_path=socket_path,
        verified_artifacts=verified,
    )

    def _shutdown(signum: int, _frame: Any) -> None:
        print(f"[sudo-safeguardd] signal {signum}, shutting down", flush=True)
        daemon.stop()
        supervisor.stop()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        router.start()
        supervisor.start()
        daemon.serve_forever()
    except Exception as exc:
        print(f"[sudo-safeguardd] FATAL daemon error (fail-closed): {exc}", file=sys.stderr, flush=True)
        supervisor.stop()
        return 1
    finally:
        supervisor.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

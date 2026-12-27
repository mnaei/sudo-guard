"""Tests for per-(user, tty) session circuit breaker and deny_untrusted_script_owner."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from sudo_safeguard import cli
from sudo_safeguard.audit_log import HashChainedAuditLog
from sudo_safeguard.circuit_breaker import SessionCircuitBreaker
from sudo_safeguard.daemon import SudoGuardDaemon
from sudo_safeguard.router import ModernBertRouter
from sudo_safeguard.self_protect import check_self_protection
from tests.conftest import make_request


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeSupervisor:
    ready = True

    def evaluate(self, _req: dict[str, Any]) -> dict[str, Any]:
        return {
            "verdict": "ALLOW",
            "risk": "low",
            "reason": "Fake Sys2 ALLOW.",
            "source": "sys2:fake",
            "stage": "sys2_escalated",
        }


def test_circuit_breaker_consecutive_denies_session_isolation_cooldown_and_reset() -> None:
    clock = _FakeClock()
    cb = SessionCircuitBreaker(
        {
            "circuit_breaker_enabled": True,
            "circuit_breaker_consecutive_denies": 3,
            "circuit_breaker_window_denies": 10,
            "circuit_breaker_window_seconds": 600,
            "circuit_breaker_cooldown_seconds": 300,
        },
        clock=clock,
    )

    # Dry-run denies MUST NOT mutate live breaker state
    for _ in range(5):
        assert cb.record_decision("alice", "/dev/pts/1", "DENY", dry_run=True) is False
    assert cb.check("alice", "/dev/pts/1") is None

    # 2 live denies do not trip yet; WARN does not reset consecutive counter
    assert cb.record_decision("alice", "/dev/pts/1", "DENY") is False
    assert cb.record_decision("alice", "/dev/pts/1", "WARN") is False
    assert cb.record_decision("alice", "/dev/pts/1", "DENY") is False
    assert cb.check("alice", "/dev/pts/1") is None

    # 3rd consecutive deny trips (alice, /dev/pts/1)
    assert cb.record_decision("alice", "/dev/pts/1", "DENY") is True
    tripped = cb.check("alice", "/dev/pts/1")
    assert tripped is not None
    assert tripped["verdict"] == "DENY"
    assert tripped["stage"] == "circuit_breaker"
    assert tripped["source"] == "circuit-breaker"
    assert tripped["cooldown_remaining_seconds"] == 300

    # Other TTYs and other users remain isolated
    assert cb.check("alice", "/dev/pts/2") is None
    assert cb.check("bob", "/dev/pts/1") is None
    assert cb.check("alice", "") is None

    # Cooldown expiration auto-recovers
    clock.advance(299.0)
    assert cb.check("alice", "/dev/pts/1") is not None
    clock.advance(2.0)
    assert cb.check("alice", "/dev/pts/1") is None

    # Empty tty maps to "notty" and manual reset clears immediately
    for _ in range(3):
        cb.record_decision("alice", "", "DENY")
    assert cb.check("alice", "") is not None
    assert cb.reset(user="alice", tty="notty") == 1
    assert cb.check("alice", "") is None


def test_circuit_breaker_rolling_window_trips_even_with_interleaved_allows() -> None:
    clock = _FakeClock()
    cb = SessionCircuitBreaker(
        {
            "circuit_breaker_enabled": True,
            "circuit_breaker_consecutive_denies": 3,
            "circuit_breaker_window_denies": 4,
            "circuit_breaker_window_seconds": 60,
            "circuit_breaker_cooldown_seconds": 120,
        },
        clock=clock,
    )

    # Interleave ALLOW after every DENY so consecutive never reaches 3, but window reaches 4
    for _ in range(3):
        assert cb.record_decision("alice", "/dev/pts/3", "DENY") is False
        assert cb.record_decision("alice", "/dev/pts/3", "ALLOW") is False
        clock.advance(5.0)
    assert cb.check("alice", "/dev/pts/3") is None
    assert cb.record_decision("alice", "/dev/pts/3", "DENY") is True
    tripped = cb.check("alice", "/dev/pts/3")
    assert tripped is not None
    assert "window" in tripped["reason"]


def test_circuit_breaker_thread_safety_under_concurrent_load() -> None:
    cb = SessionCircuitBreaker({
        "circuit_breaker_enabled": True,
        "circuit_breaker_consecutive_denies": 5,
        "circuit_breaker_window_denies": 20,
        "circuit_breaker_window_seconds": 600,
        "circuit_breaker_cooldown_seconds": 300,
    })
    errors: list[Exception] = []

    def _worker(tid: int) -> None:
        try:
            for i in range(50):
                tty = f"/dev/pts/{tid % 4}"
                cb.check("alice", tty)
                cb.record_decision("alice", tty, "DENY" if i % 2 == 0 else "ALLOW")
                cb.status()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    st = cb.status()
    assert st["enabled"] is True


def test_daemon_circuit_breaker_end_to_end_dry_run_and_cli_reset(
    example_policy: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = _FakeClock()
    policy = {
        **example_policy,
        "circuit_breaker_enabled": True,
        "circuit_breaker_consecutive_denies": 3,
        "circuit_breaker_cooldown_seconds": 300,
    }
    sock_path = tmp_path / "guard.sock"
    log = HashChainedAuditLog(tmp_path / "decisions.jsonl", fsync=False)
    router = ModernBertRouter(policy, infer_fn=lambda _t: (0.99, 0.005, 0.005, 5.0))
    router.start()
    cb = SessionCircuitBreaker(policy, clock=clock)
    daemon = SudoGuardDaemon(
        policy=policy,
        router=router,
        supervisor=_FakeSupervisor(),  # type: ignore[arg-type]
        audit_log=log,
        socket_path=sock_path,
        allowed_uids=frozenset({os.geteuid()}),
        circuit_breaker=cb,
    )
    t = threading.Thread(target=daemon.serve_forever, daemon=True)
    t.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not sock_path.exists():
        time.sleep(0.02)

    def _send(obj: dict[str, Any]) -> dict[str, Any]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(5.0)
            s.connect(str(sock_path))
            s.sendall((json.dumps(obj) + "\n").encode("utf-8"))
            s.shutdown(socket.SHUT_WR)
            chunks = []
            while True:
                b = s.recv(65536)
                if not b:
                    break
                chunks.append(b)
                if b"\n" in b:
                    break
            return json.loads(b"".join(chunks).split(b"\n", 1)[0].decode("utf-8"))

    try:
        # 1. Dry-run denies do NOT trip breaker
        for _ in range(4):
            r_dry = _send(make_request(target_argv=["visudo"], dry_run=True))
            assert r_dry["verdict"] == "DENY"
            assert r_dry["action"] == "dry_run"
        r_ok = _send(make_request(target_argv=["apt-get", "update"]))
        assert r_ok["verdict"] == "ALLOW"
        assert r_ok["action"] == "approve"

        # 2. 3 live denies trip breaker
        for idx in range(3):
            r_deny = _send(make_request(target_argv=["rm", "-rf", "/etc/nonexistent-test"]))
            assert r_deny["verdict"] == "DENY"
            assert r_deny["stage"] == "ast_guard"
            if idx == 2:
                assert r_deny.get("circuit_breaker_tripped") is True

        # 3. Benign command is now blocked by circuit breaker!
        r_blocked = _send(make_request(target_argv=["apt-get", "update"]))
        assert r_blocked["verdict"] == "DENY"
        assert r_blocked["stage"] == "circuit_breaker"
        assert r_blocked["action"] == "require_password"

        # 4. Ping reports active tripped session
        ping = _send({"action": "ping"})
        assert ping["circuit_breaker"]["active_tripped_count"] == 1

        # 5. CLI reset-breaker clears the session over Unix socket
        _ = capsys.readouterr()
        rc = cli.main(["reset-breaker", "--socket", str(sock_path), "--user", "alice", "--json"])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is True
        assert out["cleared_sessions"] == 1

        # 6. Benign command is allowed again immediately after manual reset
        r_after = _send(make_request(target_argv=["apt-get", "update"]))
        assert r_after["verdict"] == "ALLOW"
        assert r_after["action"] == "approve"
    finally:
        daemon.stop()
        t.join(timeout=3.0)


def test_deny_untrusted_script_owner_blocks_non_root_and_user_writable_dirs(
    example_policy: dict[str, Any], tmp_path: Path
) -> None:
    strict_policy = {**example_policy, "deny_untrusted_script_owner": True}
    default_policy = {**example_policy, "deny_untrusted_script_owner": False}

    # 1. Non-root owned script: allowed past Stage 0 by default, hard-blocked when strict
    non_root_req = make_request(
        target_argv=["bash", "/usr/local/sbin/ops.sh"],
        script_snippets=[
            {
                "path": "/usr/local/sbin/ops.sh",
                "sha256": "a" * 64,
                "mode": "0755",
                "owner_uid": 1001,
                "world_writable": False,
                "is_symlink": False,
                "untrusted_owner": True,
                "content": "#!/bin/bash\necho ok\n",
            }
        ],
    )
    assert check_self_protection(non_root_req, default_policy) is None
    res_uid = check_self_protection(non_root_req, strict_policy)
    assert res_uid is not None
    assert res_uid["stage"] == "self_protect"
    assert res_uid["source"] == "self-protect:untrusted-script-owner"

    # 2. Root-owned script inside user-writable dir (/tmp or /home/alice or chmod 0777 dir) -> blocked when strict!
    for unsafe_path in ["/tmp/root_script.sh", "/home/alice/root_script.sh", str(tmp_path / "run.sh")]:
        req_dir = make_request(
            target_argv=["bash", unsafe_path],
            script_snippets=[
                {
                    "path": unsafe_path,
                    "sha256": "b" * 64,
                    "mode": "0755",
                    "owner_uid": 0,
                    "world_writable": False,
                    "is_symlink": False,
                    "untrusted_owner": False,
                    "content": "#!/bin/bash\necho ok\n",
                }
            ],
        )
        res_dir = check_self_protection(req_dir, strict_policy)
        assert res_dir is not None, f"Expected untrusted dir block for {unsafe_path}"
        assert res_dir["stage"] == "self_protect"
        assert res_dir["source"] == "self-protect:untrusted-script-dir"

    # 3. Root-owned script in root-owned non-writable system dir (/usr/local/sbin) -> passes Stage 0!
    safe_root_req = make_request(
        target_argv=["bash", "/usr/local/sbin/trusted_backup.sh"],
        script_snippets=[
            {
                "path": "/usr/local/sbin/trusted_backup.sh",
                "sha256": "c" * 64,
                "mode": "0755",
                "owner_uid": 0,
                "world_writable": False,
                "is_symlink": False,
                "untrusted_owner": False,
                "content": "#!/bin/bash\necho ok\n",
            }
        ],
    )
    assert check_self_protection(safe_root_req, strict_policy) is None

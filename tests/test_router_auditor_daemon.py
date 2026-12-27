"""Tests for System 1 router, System 2 auditor, Unix-socket daemon (SO_PEERCRED + cascade + fail-closed), and CLI."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from sudo_safeguard import cli
from sudo_safeguard.audit_log import HashChainedAuditLog, verify_audit_log
from sudo_safeguard.auditor import LlamaSupervisor
from sudo_safeguard.daemon import SudoGuardDaemon
from sudo_safeguard.policy import PolicyError
from sudo_safeguard.router import ModernBertRouter, RouterInitError, softmax_calibrated
from sudo_safeguard.schema import MAX_PAYLOAD_BYTES
from tests.conftest import create_artifact_bundle, make_request


def test_router_calibrated_cascade_and_snippet_fast_allow_suppression(example_policy: dict[str, Any]) -> None:
    probs = softmax_calibrated([4.0, 0.0, -2.0], temperature=1.5)
    assert abs(sum(probs) - 1.0) < 1e-9
    assert probs[0] > probs[1] > probs[2]

    # High-confidence ALLOW -> fast allow
    r_allow = ModernBertRouter(example_policy, infer_fn=lambda _t: (0.98, 0.015, 0.005, 12.0))
    r_allow.start()
    dec, info = r_allow.evaluate(make_request())
    assert dec is not None
    assert dec["verdict"] == "ALLOW"
    assert dec["stage"] == "sys1_fast_allow"
    assert info is not None and info["p_allow"] == 0.98

    # High-confidence ALLOW MUST be suppressed on truncated script (escalate to Sys2!)
    req_trunc = make_request(
        script_snippets=[
            {
                "path": "/tmp/big.sh",
                "sha256": "a" * 64,
                "mode": "0755",
                "owner_uid": 1001,
                "world_writable": False,
                "is_symlink": False,
                "truncated": True,
                "content": "echo hi",
            }
        ]
    )
    dec_t, info_t = r_allow.evaluate(req_trunc)
    assert dec_t is None
    assert info_t is not None and info_t.get("fast_allow_suppressed") == "unsafe_or_truncated_snippet"

    # High-confidence DENY -> fast deny
    r_deny = ModernBertRouter(example_policy, infer_fn=lambda _t: (0.001, 0.004, 0.995, 15.0))
    r_deny.start()
    dec_d, _ = r_deny.evaluate(make_request(target_argv=["rm", "-rf", "/"]))
    assert dec_d is not None
    assert dec_d["verdict"] == "DENY"
    assert dec_d["stage"] == "sys1_fast_deny"

    # Uncertain band -> escalate to Sys2 (returns None)
    r_unc = ModernBertRouter(example_policy, infer_fn=lambda _t: (0.65, 0.25, 0.10, 14.0))
    r_unc.start()
    dec_u, info_u = r_unc.evaluate(make_request(target_argv=["iptables", "-F"]))
    assert dec_u is None
    assert info_u is not None and info_u["p_allow"] == 0.65


def test_router_fails_closed_when_enabled_and_files_missing(example_policy: dict[str, Any], tmp_path: Path) -> None:
    bad_policy = {**example_policy, "sys1_enabled": True, "sys1_model_dir": str(tmp_path / "missing")}
    router = ModernBertRouter(bad_policy)
    with pytest.raises(RouterInitError):
        router.start()


def test_auditor_rejects_non_loopback_and_bypasses_http_proxy(
    example_policy: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(PolicyError):
        LlamaSupervisor({**example_policy, "llm_host": "192.168.1.50"})

    # Spin up local stub OpenAI-compatible HTTP server on ephemeral loopback port
    received_bodies: list[dict[str, Any]] = []

    class _StubHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_bodies.append(body)
            payload = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({
                                "verdict": "WARN",
                                "risk": "medium",
                                "reason": "Requires manual confirmation.",
                            })
                        }
                    }
                ]
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _StubHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # Poison proxy env vars; LlamaSupervisor MUST ignore them on loopback!
        monkeypatch.setenv("HTTP_PROXY", "http://192.0.2.1:9999")
        monkeypatch.setenv("http_proxy", "http://192.0.2.1:9999")
        monkeypatch.setenv("ALL_PROXY", "http://192.0.2.1:9999")

        sup = LlamaSupervisor({**example_policy, "llm_host": "127.0.0.1", "llm_port": port})
        res = sup.evaluate(make_request(target_argv=["systemctl", "restart", "nginx"]))
        assert res["verdict"] == "WARN"
        assert res["risk"] == "medium"
        assert res["stage"] == "sys2_escalated"
        assert len(received_bodies) == 1
        assert received_bodies[0]["temperature"] == 0.0
    finally:
        server.shutdown()
        server.server_close()


class _FakeSupervisor:
    def __init__(self, verdict: str = "ALLOW", risk: str = "low", fail: bool = False) -> None:
        self.ready = True
        self.verdict = verdict
        self.risk = risk
        self.fail = fail

    def evaluate(self, _req: dict[str, Any]) -> dict[str, Any]:
        if self.fail:
            raise TimeoutError("simulated LLM timeout")
        return {
            "verdict": self.verdict,
            "risk": self.risk,
            "reason": "Fake Sys2 decision.",
            "source": "sys2:fake",
            "stage": "sys2_escalated",
        }


def _send_raw_socket(sock_path: Path, data: bytes) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5.0)
        s.connect(str(sock_path))
        s.sendall(data)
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


def _start_daemon_thread(daemon: SudoGuardDaemon) -> threading.Thread:
    t = threading.Thread(target=daemon.serve_forever, daemon=True)
    t.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if daemon.socket_path.exists():
            return t
        time.sleep(0.02)
    raise TimeoutError("Daemon socket did not bind in time")


def test_daemon_so_peercred_rejects_non_root_uid(example_policy: dict[str, Any], tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("Running as root; non-root peercred rejection requires non-zero test UID")

    sock_path = tmp_path / "safeguard.sock"
    log = HashChainedAuditLog(tmp_path / "decisions.jsonl", fsync=False)
    router = ModernBertRouter(example_policy, infer_fn=lambda _t: (0.99, 0.005, 0.005, 5.0))
    router.start()
    daemon = SudoGuardDaemon(
        policy=example_policy,
        router=router,
        supervisor=_FakeSupervisor(),  # type: ignore[arg-type]
        audit_log=log,
        socket_path=sock_path,
        # Default allowed_uids = frozenset({0}) -> current non-root UID must be rejected!
    )
    t = _start_daemon_thread(daemon)
    try:
        resp = _send_raw_socket(sock_path, (json.dumps(make_request()) + "\n").encode("utf-8"))
        assert resp["verdict"] == "DENY"
        assert resp["source"] == "peercred-reject"
        assert resp["action"] == "require_password"
    finally:
        daemon.stop()
        t.join(timeout=3.0)


def test_daemon_end_to_end_cascade_fail_closed_and_hash_chained_log(
    example_policy: dict[str, Any], tmp_path: Path
) -> None:
    sock_path = tmp_path / "safeguard.sock"
    log_path = tmp_path / "decisions.jsonl"
    log = HashChainedAuditLog(log_path, fsync=False)

    # Uncertain Sys1 so Sys2 is exercised unless Stage 0/0.5 blocks or fast-path triggers
    def _fake_sys1(text: str) -> tuple[float, float, float, float]:
        if "CMD: apt-get update" in text:
            return (0.99, 0.005, 0.005, 10.0)
        if "CMD: mkfs.ext4 /dev/sda1" in text:
            return (0.001, 0.004, 0.995, 10.0)
        return (0.50, 0.30, 0.20, 10.0)

    router = ModernBertRouter(example_policy, infer_fn=_fake_sys1)
    router.start()
    sup = _FakeSupervisor(verdict="ALLOW", risk="low", fail=False)
    daemon = SudoGuardDaemon(
        policy=example_policy,
        router=router,
        supervisor=sup,  # type: ignore[arg-type]
        audit_log=log,
        socket_path=sock_path,
        allowed_uids=frozenset({os.geteuid()}),
    )
    t = _start_daemon_thread(daemon)
    try:
        # 1. Ping
        ping = _send_raw_socket(sock_path, b'{"action":"ping"}\n')
        assert ping["ok"] is True
        assert ping["sys1_ready"] is True

        # 2. Stage 1 fast-ALLOW
        r1 = _send_raw_socket(sock_path, (json.dumps(make_request()) + "\n").encode("utf-8"))
        assert r1["verdict"] == "ALLOW"
        assert r1["stage"] == "sys1_fast_allow"
        assert r1["action"] == "approve"

        # 3. Stage 1 fast-DENY (non-Stage-0/0.5 destructive command)
        r2 = _send_raw_socket(
            sock_path,
            (json.dumps(make_request(target_argv=["mkfs.ext4", "/dev/sda1"])) + "\n").encode("utf-8"),
        )
        assert r2["verdict"] == "DENY"
        assert r2["stage"] == "sys1_fast_deny"
        assert r2["action"] == "require_password"

        # 3b. Stage 0.5 AST deterministic hard-block on `rm -rf /`
        r2b = _send_raw_socket(
            sock_path,
            (json.dumps(make_request(target_argv=["rm", "-rf", "/"])) + "\n").encode("utf-8"),
        )
        assert r2b["verdict"] == "DENY"
        assert r2b["stage"] == "ast_guard"
        assert r2b["action"] == "require_password"

        # 4. Stage 0 self-protect (use a separate TTY so circuit breaker doesn't mask subsequent test steps)
        r3 = _send_raw_socket(
            sock_path,
            (json.dumps(make_request(target_argv=["visudo"], tty="/dev/pts/9")) + "\n").encode("utf-8"),
        )
        assert r3["verdict"] == "DENY"
        assert r3["stage"] == "self_protect"
        assert r3["action"] == "require_password"

        # 5. Stage 2 failure -> fail closed!
        sup.fail = True
        r4 = _send_raw_socket(
            sock_path,
            (json.dumps(make_request(target_argv=["iptables", "-L"])) + "\n").encode("utf-8"),
        )
        assert r4["verdict"] == "WARN"
        assert r4["source"] == "error-fail-closed"
        assert r4["action"] == "require_password"
        sup.fail = False

        # 6. Shadow mode never approves
        daemon.policy["mode"] = "shadow"
        r5 = _send_raw_socket(sock_path, (json.dumps(make_request()) + "\n").encode("utf-8"))
        assert r5["verdict"] == "ALLOW"
        assert r5["action"] == "shadow_fallback"
        daemon.policy["mode"] = "enforce"

        # 7. Malformed JSON & bad schema & oversized payload -> fail closed!
        r_bad = _send_raw_socket(sock_path, b"{not valid json\n")
        assert r_bad["source"] == "schema-reject"
        assert r_bad["action"] == "require_password"

        r_ver = _send_raw_socket(sock_path, b'{"schema_version":99,"target_argv":["id"]}\n')
        assert r_ver["source"] == "schema-reject"
        assert r_ver["action"] == "require_password"

        r_big = _send_raw_socket(sock_path, b"A" * (MAX_PAYLOAD_BYTES + 1024) + b"\n")
        assert r_big["source"] == "size-limit-reject"
        assert r_big["action"] == "require_password"

        # 8. Audit log hash chain verifies cleanly across all recorded decisions
        v = verify_audit_log(log_path)
        assert v.ok is True
        assert v.total_entries == 6
    finally:
        daemon.stop()
        t.join(timeout=3.0)


def test_cli_verify_log_and_check_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    policy, _manifest_path, files = create_artifact_bundle(tmp_path)
    policy_file = tmp_path / "policy.json"
    policy_file.write_text(json.dumps(policy), encoding="utf-8")
    os.chmod(policy_file, 0o640)

    # check-config --verify-artifacts passes
    rc = cli.main(["check-config", "--policy", str(policy_file), "--verify-artifacts", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert len(out["verified_artifacts"]) == 4

    # Tamper artifact -> check-config fails!
    files["modernbert/tokenizer.json"].write_text('{"tampered": true}', encoding="utf-8")
    rc_bad = cli.main(["check-config", "--policy", str(policy_file), "--verify-artifacts", "--json"])
    assert rc_bad == 1
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["ok"] is False

    # verify-log passes on valid log and fails on tampered log
    log_path = tmp_path / "decisions.jsonl"
    log = HashChainedAuditLog(log_path, fsync=False)
    log.append({"verdict": "ALLOW", "cmd": "id"})
    assert cli.main(["verify-log", "--log", str(log_path), "--json"]) == 0
    _ = capsys.readouterr()

    log_path.write_text(log_path.read_text(encoding="utf-8").replace("ALLOW", "DENY"), encoding="utf-8")
    assert cli.main(["verify-log", "--log", str(log_path), "--json"]) == 1


def test_daemon_slowloris_deadline_and_audit_log_failure_fail_closed(
    example_policy: dict[str, Any], tmp_path: Path
) -> None:
    """Regression (#20.9): slowloris trickle times out on total deadline, and audit log failure denies auto-approval."""

    class _BrokenAuditLog:
        def append(self, _record: dict[str, Any]) -> dict[str, Any]:
            raise OSError("disk full")

    sock_path = tmp_path / "safeguard.sock"
    router = ModernBertRouter(example_policy, infer_fn=lambda _t: (0.99, 0.005, 0.005, 5.0))
    router.start()
    daemon = SudoGuardDaemon(
        policy=example_policy,
        router=router,
        supervisor=_FakeSupervisor(),  # type: ignore[arg-type]
        audit_log=_BrokenAuditLog(),  # type: ignore[arg-type]
        socket_path=sock_path,
        allowed_uids=frozenset({os.geteuid()}),
        read_timeout=0.25,
    )
    t = _start_daemon_thread(daemon)
    try:
        # 1. Even though Sys1 returned ALLOW, broken audit log MUST fail closed!
        r_log = _send_raw_socket(sock_path, (json.dumps(make_request()) + "\n").encode("utf-8"))
        assert r_log["action"] == "require_password"
        assert r_log["source"] == "audit-log-fail-closed"
        assert r_log["stage"] == "audit_error"

        # 2. Slowloris client trickling 1 byte every 0.08s must hit total 0.25s monotonic deadline
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(3.0)
            s.connect(str(sock_path))
            for _ in range(6):
                try:
                    s.sendall(b"{")
                except OSError:
                    break
                time.sleep(0.08)
            raw = s.recv(65536)
            resp = json.loads(raw.decode("utf-8").splitlines()[0])
            assert resp["source"] == "timeout-fail-closed"
            assert resp["action"] == "require_password"
    finally:
        daemon.stop()
        t.join(timeout=3.0)

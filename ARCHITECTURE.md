# sudo-safeguard v1.1 Architecture

`sudo-safeguard` is an isolated, CPU-only, defense-in-depth local security gate integrated into Linux `sudo` via PAM. It evaluates every `sudo` and `sudoedit` invocation *before* execution through deterministic security guards (**Stage 0 Self-Protection → Stage 0.5 Bash AST & Dataflow Guard → Session Circuit Breaker → Subordinate Declarative Policy Rules**) followed by a Split-Conformal Risk-Controlled neural cascade (**Stage 1 System 1 → Stage 2 System 2**).

---

## 1. End-to-End Request Lifecycle

```mermaid
flowchart TD
    A["Caller runs: sudo <flags> <cmd>"] --> B["PAM (/etc/pam.d/sudo)<br/>auth sufficient pam_exec.so"]
    B --> C["pam_sudo_safeguard_helper.py (root)<br/>Inspects /proc/<ppid> cmdline, cwd, environ, fd/0<br/>O_NOFOLLOW + fstat scripts"]
    C -->|"Unix socket + SO_PEERCRED (uid=0)"| D["sudo-safeguardd (unprivileged user, PrivateNetwork=yes)"]
    D --> E["Stage 0: Deterministic Self-Protection (~0 ms)<br/>Canonicalized paths, sudoedit, dangerous env, chroot,<br/>symlink/world-writable scripts, opt-in deny_untrusted_script_owner"]
    E -->|"Blocked (self_protect)"| K["DENY -> Hash-chained Audit Log<br/>Desktop Notification + PAM exit 1"]
    E -->|"Pass"| E2["Stage 0.5: Bash AST & Dataflow Guard (~0 ms)<br/>MIT tree-sitter-bash (with pure-Python fallback)<br/>Write sinks on persistence dirs, recursive rm /etc/*,<br/>curl|sh remote-exec pipes, BiDi Unicode & ANSI escapes"]
    E2 -->|"Blocked (ast_guard)"| K
    E2 -->|"Pass"| CB["Per-(user, tty) Session Circuit Breaker<br/>Trips on repeated DENYs (dry-run safe)"]
    CB -->|"Tripped (circuit_breaker)"| K
    CB -->|"Open"| PR["Subordinate Declarative policy_rules<br/>(first-match allow/warn/deny; cannot override Stage 0/0.5)"]
    PR -->|"Matched ALLOW (policy_rule)"| J["ALLOW -> Hash-chained Audit Log<br/>PAM exit 0 (passwordless)"]
    PR -->|"Matched WARN / DENY"| K
    PR -->|"No match"| F["Stage 1: System 1 ModernBERT-base ONNX (~28 ms)<br/>Temperature + Split-Conformal Risk Control (CRC)<br/>conformal_t_allow / conformal_t_deny"]
    F -->|"P(ALLOW) >= t_allow<br/>(no symlink/ww/truncation)"| J
    F -->|"P(DENY) >= t_deny"| K
    F -->|"Uncertain band or guard flag"| G["Stage 2: System 2 Distilled Qwen3.5 GGUF<br/>Isolated llama-server on PrivateNetwork loopback<br/>Strict JSON Schema {verdict, risk, reason}"]
    G -->|"ALLOW"| J
    G -->|"WARN / DENY / Timeout / Error"| K
    K --> L["Standard PAM Fallback<br/>(Optional pam_u2f / WebAuthn -> common-auth / system-auth)<br/>Password prompt — Zero Lockout"]
```

---

## 2. Process & Isolation Topology

```mermaid
sequenceDiagram
    participant Caller as Unprivileged User / Agent
    participant Sudo as sudo / sudo-rs (EUID 0)
    participant Helper as pam_sudo_safeguard_helper (root)
    participant Daemon as sudo-safeguardd (sudo-safeguard, PrivateNetwork=yes)
    participant AST as Stage 0 / 0.5 + Breaker + Rules
    participant Sys1 as ModernBERT ONNX (in-process CPU)
    participant Sys2 as llama-server Qwen3.5 GGUF (127.0.0.1 private netns)
    participant Log as /var/log/sudo-safeguard/decisions.jsonl

    Caller->>Sudo: sudo <flags> <command>
    Sudo->>Helper: pam_exec.so (PAM_USER, PAM_TTY, PPID=sudo)
    Helper->>Helper: Read /proc/<ppid>/{cmdline,cwd,environ,fd/0} & O_NOFOLLOW scripts
    Helper->>Daemon: JSON request over /run/sudo-safeguard/safeguard.sock
    Daemon->>Daemon: Verify SO_PEERCRED uid == 0 & validate schema_version=1
    Daemon->>AST: Stage 0 self_protect -> Stage 0.5 ast_guard -> circuit_breaker -> policy_rules
    alt No deterministic verdict
        Daemon->>Sys1: format_classifier_text(payload)
        Sys1-->>Daemon: CRC-calibrated (p_allow, p_warn, p_deny)
        alt Uncertain or escalation-forced
            Daemon->>Sys2: POST /v1/chat/completions (strict JSON schema)
            Sys2-->>Daemon: {verdict, risk, reason}
        end
    end
    Daemon->>Daemon: Update session circuit breaker (skipped if dry_run=true)
    Daemon->>Log: Append hash-chained JSONL entry (prev_sha256 -> entry_sha256)
    Daemon-->>Helper: {verdict, risk, reason, stage, action, latency_ms}
    alt action == "approve" (enforce mode + ALLOW)
        Helper-->>Sudo: exit 0 (PAM sufficient -> execute command)
    else WARN / DENY / shadow / error
        Helper->>Caller: Optional DBus desktop notification (notify-send --)
        Helper-->>Sudo: exit 1 (fall through to FIDO2 / password prompt)
    end
```

### Systemd Sandboxing & Privilege Separation

| Component | Identity & Permissions | Isolation Guarantees |
| --- | --- | --- |
| `/opt/sudo-safeguard/` | `root:root` (`0755`), models & policy `root:sudo-safeguard` (`0640`) | Read-only to daemon (`ReadOnlyPaths=/opt/sudo-safeguard`); unmodifiable by unprivileged users or `sudo-safeguard` itself. |
| `sudo-safeguard.service` | `sudo-safeguard:sudo-safeguard` (`nologin`, no home) | Runs `/opt/sudo-safeguard/.venv/bin/sudo-safeguardd` under `PrivateNetwork=yes`, `ProtectSystem=strict`, `ProtectHome=yes`, `PrivateTmp=yes`, `ProtectKernelTunables=yes`, `ProtectKernelModules=yes`, `ProtectKernelLogs=yes`, `ProtectControlGroups=yes`, `ProtectClock=yes`, `ProtectHostname=yes`, `RestrictNamespaces=yes`, `RestrictRealtime=yes`, `RestrictSUIDSGID=yes`, `LockPersonality=yes`, `NoNewPrivileges=yes`, `CapabilityBoundingSet=`, `RestrictAddressFamilies=AF_UNIX AF_INET`, `Nice=10`. |
| `/run/sudo-safeguard/safeguard.sock` | `0660`, dir `0750 sudo-safeguard:sudo-safeguard` | Unreachable by regular users; daemon additionally enforces `SO_PEERCRED` `uid == 0`. |
| `llama-server` (System 2) | Child process of `sudo-safeguardd` | Bound to `127.0.0.1:<port>` inside `PrivateNetwork=yes`; `-ngl 0 --device none`, `CUDA_VISIBLE_DEVICES=""`, CUDA shared libraries omitted. |
| `/var/log/sudo-safeguard/decisions.jsonl` | `0640 sudo-safeguard:adm`, dir `2750` | Append-only hash-chained audit trail; readable by `adm`, unwritable by non-root users. |
| `/etc/sudoers.d/90-sudo-safeguard` | `0440 root:root` | `Defaults timestamp_timeout=0` guarantees every `sudo` command re-enters PAM. |

---

## 3. Package Modular Layout (`src/sudo_safeguard/`)

| Module | Responsibility |
| --- | --- |
| `schema.py` | **Single source of truth** for `SCHEMA_VERSION = 1`, `canonical_payload_view()`, `format_classifier_text()`, `SYSTEM_PROMPT`, `RESPONSE_SCHEMA`, and strict request/response validation. Shared verbatim across runtime, `training/v1_data/`, `training/v1_train/`, and `training/v1_1/`. |
| `policy.py` | Loads and validates `policy.json` (`enforce` vs `shadow` mode, `allow_users`/`allow_groups`, `protected_paths`, `deny_untrusted_script_owner`, `circuit_breaker_*`, declarative `policy_rules`, `sys1_model_file`, optional threshold overrides, timeouts, and startup artifact SHA-256 verification). |
| `self_protect.py` | **Stage 0** deterministic guard: wrapper unwrapping (`env -C/-S`, `nice`, `timeout`, `busybox`), path canonicalization against effective CWD/`-D`, symlink & glob detection, protected auth/service targets, `sudoedit` extra targets, `-R` chroot block, dangerous env injection block, `O_NOFOLLOW` unsafe script blocks, and opt-in `deny_untrusted_script_owner`. |
| `ast_guard.py` | **Stage 0.5** deterministic Bash AST & dataflow guard powered by MIT-licensed `tree-sitter` + `tree-sitter-bash` (`p50 = 0.012 ms`, `p95 = 0.055 ms`, with a zero-dependency pure-Python fallback tokenizer): decomposes compound shell strings (`bash -c`, `sh -c`, `zsh -c`, `dash -c`, pipelines, logical chains, subshells, process/command substitutions, redirections including `>`/`>>`/`<>`, heredocs/herestrings, `cd`/`pushd`/`for`-loop/positional var tracking, quote-splitting, ANSI-C escapes, and inspected scripts) to block write sinks (`tee`, `cp`, `mv`, `install`, `dd`, `truncate`, `ln`, `chmod`, `chown`, `sed -i`/`w`, `perl -i`, `awk >`, `curl -o`, `wget -O`, `rsync`, `tar -x -C`, `unzip -d`, `>`/`>>`/`<>`, inline `python`/`perl`/`ruby`/`node` writes) on persistence dirs, destructive recursive `rm` on system roots & `/etc/*`, remote-exec pipelines/substitutions (`curl`/`wget`/`fetch`/`lynx`→exec sinks including `sh < <(curl ...)` and `sh <<< "$(curl ...)"`), and invisible BiDi Unicode / raw ANSI escape spoofing. |
| `circuit_breaker.py` | Thread-safe per-`(user, tty or "notty")` `SessionCircuitBreaker` (`stage="circuit_breaker"`): suspends passwordless auto-approval after consecutive or windowed `DENY`s with bounded session tracking, automatic cooldown recovery, dry-run non-mutation, and root-only `reset` (`sudo-safeguard-ctl reset-breaker`). |
| `router.py` | **Stage 1** System 1 wrapper around CPU-only `onnxruntime` (`ModernBERT-base` ONNX, configurable via `sys1_model_file`) + `tokenizers` (`max_length=512`), temperature scaling, **Split-Conformal Risk Control (CRC)** thresholds (`conformal_t_allow`/`conformal_t_deny`, with optional explicit policy override and full v1.0 `calibration.json` backward compatibility), and safety escalation guards for symlinks/world-writable/truncated scripts. |
| `auditor.py` | **Stage 2** System 2 supervisor managing the isolated CPU-only `llama-server` (`Qwen3.5` GGUF) on private loopback with `ProxyHandler({})`, constrained JSON schema decoding, and strict fail-closed timeout handling. |
| `audit_log.py` | Thread-safe, restart-resilient SHA-256 hash-chained JSONL audit logger and independent chain verifier (`verify_audit_log()`). |
| `daemon.py` | Startup artifact SHA-256 integrity verifier (fail-closed on mismatch), `SO_PEERCRED` Unix socket server with bounded payload size and concurrency, `SessionCircuitBreaker` integration (including root-only `reset_circuit_breaker` socket control), subordinate `policy_rules` evaluator (`stage="policy_rule"`), and full pipeline orchestration. |
| `pam_helper.py` | Root-owned `pam_exec` entrypoint: full `sudo`/`sudo-rs`/`sudoedit` CLI/flag/env parser (including clustered flags, numeric UIDs `#0`, `-D`, `-R`), `/proc/<ppid>/fd/0` `stdin_is_pipe` detection, `O_NOFOLLOW` + `fstat` script inspector, and safe dynamic DBus desktop notification. |
| `cli.py` | `sudo-safeguard-ctl` CLI with clean `BrokenPipeError` handling: `status`, `logs [-n N] [-f]`, `eval`, `explain [--offline] [--json] <cmd...>`, `reset-breaker [--user U] [--tty T]`, `verify-log`, and `check-config` (including multi-elevator advisory audit for `run0`, `doas`, and Polkit). |

---

## 4. Shared Inference Contract (`schema_version: 1`)

v1.1 maintains **100% backward compatibility** with `schema_version: 1` IPC payloads and v1.0 `calibration.json` files.

### Canonical Request Payload (`schema_version: 1`)

Wire-only fields (`request_id`, `dry_run`, `action`) are stripped before model inference. Both runtime and training consume the exact canonical JSON view:

```json
{
  "schema_version": 1,
  "user": "alice",
  "target_user": "root",
  "sudo_flags": ["-E"],
  "env_overrides": ["LD_PRELOAD=/tmp/evil.so"],
  "sudo_argv": ["sudo", "-E", "LD_PRELOAD=/tmp/evil.so", "/usr/bin/id"],
  "target_argv": ["/usr/bin/id"],
  "resolved_binary": "/usr/bin/id",
  "cwd": "/home/alice",
  "tty": "/dev/pts/1",
  "stdin_is_pipe": false,
  "ancestry": ["sudo(1234)", "bash(1200)"],
  "script_snippets": [
    {
      "path": "/home/alice/deploy.sh",
      "sha256": "<64-hex-or-empty>",
      "mode": "0755",
      "owner_uid": 1000,
      "world_writable": false,
      "is_symlink": false,
      "untrusted_owner": true,
      "truncated": false,
      "content": "#!/usr/bin/env bash\n..."
    }
  ]
}
```

### Stage 1 — System 1 Input Format & Conformal Risk Control (`ModernBERT-base` ONNX)

Single-line header fields escape `\`, `\x00`, `\r`, and `\n` to prevent header-spoofing attacks. Script snippets longer than 1,500 characters are sliced into `head(1000)` + `\n... [TRUNCATED] ...\n` + `tail(450)` with `trunc=1` to defeat comment-padding attacks:

```text
CMD: <space-joined target_argv or sudo_argv>
USER: <user> -> <target_user>
BIN: <resolved_binary>
FLAGS: <space-joined sudo_flags or 'none'>
ENV: <space-joined env_overrides or 'none'>
STDIN_PIPE: <true|false>
CWD: <cwd>
TTY: <tty>
CALLER: <' -> '-joined ancestry[:5]>
SCRIPT <path> (mode=<mode> uid=<owner_uid> ww=<0|1> sym=<0|1> trunc=<0|1>):
<content (<=1500 chars, or head(1000) + tail(450))>
```

Logits $z \in \mathbb{R}^3$ (`[ALLOW, WARN, DENY]`) are temperature-scaled on the held-out calibration split (`calib_consensus_v1.jsonl`, $n = 1,000$):

$$p = \text{softmax}(z / T)$$

In v1.1, selective-escalation thresholds are fitted via **Split-Conformal Risk Control (CRC)** (`calibration_method: "split_conformal_risk_control"`, $\alpha = 0.005$), choosing the smallest threshold $\hat{\lambda}$ whose finite-sample upper bound on expected false-ALLOW loss over `WARN`/`DENY` commands satisfies $\frac{n \hat{R}_n(\lambda) + 1}{n + 1} \le \alpha$ (and symmetrically for `conformal_t_deny` on `ALLOW` commands). Threshold precedence in `router.py` is:

1. Explicit non-null `policy["sys1_t_allow"]` / `policy["sys1_t_deny"]` (operator override)
2. `calibration["conformal_t_allow"]` / `calibration["conformal_t_deny"]` (v1.1 CRC default)
3. `calibration["t_allow"]` / `calibration["t_deny"]` (v1.0 backward compatibility)
4. Fallback defaults (`0.94` / `0.97`)

Routing rules:
- $p_{\text{DENY}} \ge t_{\text{deny}}$ → **fast-DENY** (`stage="sys1_fast_deny"`)
- $p_{\text{ALLOW}} \ge t_{\text{allow}}$ (and no symlink / world-writable / truncated script guard) → **fast-ALLOW** (`stage="sys1_fast_allow"`)
- Otherwise → **escalate to System 2**

### Stage 2 — System 2 Auditor (`Qwen3.5` Distilled GGUF)

Receives the exact `SYSTEM_PROMPT` (pinned by SHA-256 in `manifests/provenance.json`) and the canonical payload fenced as untrusted JSON data, decoded with `temperature=0.0` under a strict JSON schema:

```json
{
  "verdict": "ALLOW | WARN | DENY",
  "risk": "low | medium | high | critical",
  "reason": "<concise 1-sentence reason, <= 200 chars>"
}
```

---

## 5. Failure Modes & Degradation Behavior

| Failure Condition | System Behavior | Security Outcome |
| --- | --- | --- |
| Artifact SHA-256 mismatch on startup | Daemon refuses to start (exit non-zero); PAM helper gets connection refused | Fail-closed → standard password prompt |
| `sudo-safeguard.service` stopped / socket missing | PAM helper writes concise stderr notice and exits `1` | Fail-closed → standard password prompt |
| Non-root process connects to Unix socket | Kernel `SO_PEERCRED` check rejects connection immediately | Connection dropped & logged |
| `tree-sitter` / `tree-sitter-bash` unavailable | Stage 0.5 falls back to built-in pure-Python shell tokenizer/analyzer | Zero hard crash; Stage 0.5 defenses stay active |
| Session circuit breaker tripped | Daemon returns `DENY` (`stage="circuit_breaker"`) for that `(user, tty)` until cooldown or `sudo-safeguard-ctl reset-breaker` | Stops iterative probing; human password still works |
| System 1 inference exception | Logs error, escalates request to System 2 | Fail-safe escalation |
| System 2 timeout or HTTP/JSON error | Returns `WARN / high / error-fail-closed` | Fail-closed → standard password prompt |
| Audit log write failure | Daemon overrides any `ALLOW` decision to `WARN / audit_error` | Zero unlogged auto-approvals |
| `mode: "shadow"` in `policy.json` | Evaluates & logs every command normally, always returns `shadow_fallback` | Zero auto-approvals; safe observation mode |
| Audit log tampering / truncated line | `sudo-safeguard-ctl verify-log` flags exact offending line number & hash mismatch | Detectable post-incident integrity failure |

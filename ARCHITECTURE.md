# sudo-guard v1.0 Architecture

`sudo-guard` is an isolated, CPU-only, two-stage local security gate integrated into Linux `sudo` via PAM. It evaluates every `sudo` invocation *before* execution using a deterministic pre-filter followed by a temperature-calibrated neural cascade (**System 1 → System 2**).

---

## 1. End-to-End Request Lifecycle

```mermaid
flowchart TD
    A["Caller runs: sudo <flags> <cmd>"] --> B["PAM (/etc/pam.d/sudo)<br/>auth sufficient pam_exec.so"]
    B --> C["pam_sudo_guard_helper.py (root)<br/>Inspects /proc/<ppid> cmdline, cwd, environ, fd/0<br/>O_NOFOLLOW + fstat scripts"]
    C -->|"Unix socket + SO_PEERCRED (uid=0)"| D["sudo-guardd (unprivileged user, PrivateNetwork=yes)"]
    D --> E["Stage 0: Deterministic Self-Protection (~0 ms)<br/>Canonicalized paths, sudoedit, dangerous env, chroot"]
    E -->|"Blocked"| K["DENY -> Hash-chained Audit Log<br/>Desktop Notification + PAM exit 1"]
    E -->|"Pass"| F["Stage 1: System 1 ModernBERT-base ONNX (~20 ms)<br/>Calibrated P(ALLOW), P(WARN), P(DENY)"]
    F -->|"P(ALLOW) >= t_allow<br/>(no symlink/ww/truncation)"| J["ALLOW -> Hash-chained Audit Log<br/>PAM exit 0 (passwordless)"]
    F -->|"P(DENY) >= t_deny"| K
    F -->|"Uncertain band or guard flag"| G["Stage 2: System 2 Distilled Qwen3.5 GGUF<br/>Isolated llama-server on PrivateNetwork loopback<br/>Strict JSON Schema {verdict, risk, reason}"]
    G -->|"ALLOW"| J
    G -->|"WARN / DENY / Timeout / Error"| K
    K --> L["Standard PAM Fallback<br/>(@include common-auth / system-auth)<br/>Password prompt — Zero Lockout"]
```

---

## 2. Process & Isolation Topology

```mermaid
sequenceDiagram
    participant Caller as Unprivileged User / Agent
    participant Sudo as sudo / sudo-rs (EUID 0)
    participant Helper as pam_sudo_guard_helper (root)
    participant Daemon as sudo-guardd (sudo-guard, PrivateNetwork=yes)
    participant Sys1 as ModernBERT ONNX (in-process CPU)
    participant Sys2 as llama-server Qwen3.5 GGUF (127.0.0.1 private netns)
    participant Log as /var/log/sudo-guard/decisions.jsonl

    Caller->>Sudo: sudo <flags> <command>
    Sudo->>Helper: pam_exec.so (PAM_USER, PAM_TTY, PPID=sudo)
    Helper->>Helper: Read /proc/<ppid>/{cmdline,cwd,environ,fd/0} & O_NOFOLLOW scripts
    Helper->>Daemon: JSON request over /run/sudo-guard/guard.sock
    Daemon->>Daemon: Verify SO_PEERCRED uid == 0 & validate schema_version=1
    Daemon->>Daemon: Stage 0 self_protect & dangerous env/chroot check
    alt Not blocked by Stage 0
        Daemon->>Sys1: format_classifier_text(payload)
        Sys1-->>Daemon: Calibrated (p_allow, p_warn, p_deny)
        alt Uncertain or escalation-forced
            Daemon->>Sys2: POST /v1/chat/completions (strict JSON schema)
            Sys2-->>Daemon: {verdict, risk, reason}
        end
    end
    Daemon->>Log: Append hash-chained JSONL entry (prev_sha256 -> entry_sha256)
    Daemon-->>Helper: {verdict, risk, reason, stage, action, latency_ms}
    alt action == "approve" (enforce mode + ALLOW)
        Helper-->>Sudo: exit 0 (PAM sufficient -> execute command)
    else WARN / DENY / shadow / error
        Helper->>Caller: Optional DBus desktop notification (notify-send --)
        Helper-->>Sudo: exit 1 (fall through to password prompt)
    end
```

### Systemd Sandboxing & Privilege Separation

| Component | Identity & Permissions | Isolation Guarantees |
| --- | --- | --- |
| `/opt/sudo-guard/` | `root:root` (`0755`), models & policy `root:sudo-guard` (`0640`) | Read-only to daemon (`ReadOnlyPaths=/opt/sudo-guard`); unmodifiable by unprivileged users or `sudo-guard` itself. |
| `sudo-guard.service` | `sudo-guard:sudo-guard` (`nologin`, no home) | Runs `/opt/sudo-guard/.venv/bin/sudo-guardd` under `PrivateNetwork=yes`, `ProtectSystem=strict`, `ProtectHome=yes`, `PrivateTmp=yes`, `ProtectKernelTunables=yes`, `ProtectKernelModules=yes`, `ProtectKernelLogs=yes`, `ProtectControlGroups=yes`, `ProtectClock=yes`, `ProtectHostname=yes`, `RestrictNamespaces=yes`, `RestrictRealtime=yes`, `RestrictSUIDSGID=yes`, `LockPersonality=yes`, `NoNewPrivileges=yes`, `CapabilityBoundingSet=`, `RestrictAddressFamilies=AF_UNIX AF_INET`, `Nice=10`. |
| `/run/sudo-guard/guard.sock` | `0660`, dir `0750 sudo-guard:sudo-guard` | Unreachable by regular users; daemon additionally enforces `SO_PEERCRED` `uid == 0`. |
| `llama-server` (System 2) | Child process of `sudo-guardd` | Bound to `127.0.0.1:<port>` inside `PrivateNetwork=yes`; `-ngl 0 --device none`, `CUDA_VISIBLE_DEVICES=""`, CUDA shared libraries omitted. |
| `/var/log/sudo-guard/decisions.jsonl` | `0640 sudo-guard:adm`, dir `2750` | Append-only hash-chained audit trail; readable by `adm`, unwritable by non-root users. |
| `/etc/sudoers.d/90-sudo-guard` | `0440 root:root` | `Defaults timestamp_timeout=0` guarantees every `sudo` command re-enters PAM. |

---

## 3. Package Modular Layout (`src/sudo_guard/`)

| Module | Responsibility |
| --- | --- |
| `schema.py` | **Single source of truth** for `SCHEMA_VERSION = 1`, `canonical_payload_view()`, `format_classifier_text()`, `SYSTEM_PROMPT`, `RESPONSE_SCHEMA`, and strict request/response validation. Shared verbatim with `training/v1_data/` and `training/v1_train/`. |
| `policy.py` | Loads and validates `policy.json` (`enforce` vs `shadow` mode, allowlisted users, protected paths, thresholds, timeouts, artifact SHA-256 verification config). |
| `self_protect.py` | Stage 0 deterministic guard: path canonicalization against effective CWD/`-D`, symlink resolution, protected path/service blocking, `sudoedit` target checks, `-R` chroot blocking, and dangerous environment injection blocking. |
| `router.py` | Stage 1 System 1 wrapper around CPU-only `onnxruntime` (`ModernBERT-base` FP32 ONNX) + `tokenizers` (`max_length=512`), temperature scaling, risk-controlled thresholds (`t_allow`, `t_deny`), and safety escalation guards for symlinks/world-writable/truncated scripts. |
| `auditor.py` | Stage 2 System 2 supervisor managing the isolated CPU-only `llama-server` (`Qwen3.5` GGUF) on private loopback with `ProxyHandler({})`, constrained JSON schema decoding, and strict fail-closed timeout handling. |
| `audit_log.py` | Thread-safe, restart-resilient SHA-256 hash-chained JSONL audit logger and independent chain verifier (`verify_log()`). |
| `daemon.py` | Startup artifact SHA-256 integrity verifier (fail-closed on mismatch), `SO_PEERCRED` Unix socket server with bounded payload size and concurrency, and Stage 0 → Stage 1 → Stage 2 orchestration. |
| `pam_helper.py` | Root-owned `pam_exec` entrypoint: full `sudo`/`sudo-rs`/`sudoedit` CLI/flag/env parser (including clustered flags, numeric UIDs `#0`, `-D`, `-R`), `/proc/<ppid>/fd/0` `stdin_is_pipe` detection, `O_NOFOLLOW` + `fstat` script inspector, and safe dynamic DBus desktop notification. |
| `cli.py` | `sudo-guard-ctl` CLI: `status`, `logs [-n N] [-f]`, `eval <cmd>`, `verify-log`, and `check-config`. |

---

## 4. Shared v1.0 Inference Contract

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

### Stage 1 — System 1 Input Format (`ModernBERT-base` ONNX)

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

Logits $z \in \mathbb{R}^3$ (`[ALLOW, WARN, DENY]`) are temperature-scaled on a held-out calibration set:

$$p = \text{softmax}(z / T)$$

- $p_{\text{ALLOW}} \ge t_{\text{allow}}$ (and no symlink / world-writable / truncated script guard) → **fast-ALLOW**
- $p_{\text{DENY}} \ge t_{\text{deny}}$ → **fast-DENY**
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
| `sudo-guard.service` stopped / socket missing | PAM helper writes concise stderr notice and exits `1` | Fail-closed → standard password prompt |
| Non-root process connects to Unix socket | Kernel `SO_PEERCRED` check rejects connection immediately | Connection dropped & logged |
| System 1 inference exception | Logs error, escalates request to System 2 | Fail-safe escalation |
| System 2 timeout or HTTP/JSON error | Returns `WARN / high / error-fail-closed` | Fail-closed → standard password prompt |
| `mode: "shadow"` in `policy.json` | Evaluates & logs every command normally, always returns `shadow_fallback` | Zero auto-approvals; safe observation mode |
| Audit log tampering / truncated line | `sudo-guard-ctl verify-log` flags exact offending line number & hash mismatch | Detectable post-incident integrity failure |

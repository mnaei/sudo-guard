# Hardening, Agent Sandboxing & Multi-Elevator Guide

`sudo-safeguard` is designed to fill a specific architectural boundary: **OS-level, per-command screening of Linux `sudo` and `sudoedit` elevation** (replacing blanket `NOPASSWD` rules without locking out human administrators).

It is **not** a substitute for confining unprivileged AI coding agents, nor does it confine what an already-approved root process does after `execve()`. Maximum security comes from **layered defense-in-depth**: confining unprivileged agent work inside an OS sandbox, gating legitimate host elevation through `sudo-safeguard`, bounding post-approval execution with `sudo-rs` `NOEXEC`, and closing alternative privilege-escalation paths.

---

## 1. Defense-in-Depth Architecture: Pairing `sudo-safeguard` with Agent Sandboxes

Unprivileged agent sandboxes and `sudo-safeguard` are **orthogonal and complementary**:

- **Unprivileged Agent Sandboxes** (`OpenShell`, `nono`, `sandbox-runtime`, `Codex`) restrict day-to-day file writes, secret access, and outbound network egress using Linux kernel primitives (`Landlock`, `seccomp`, `bubblewrap`, namespaces, proxy-injected credentials) with `NoNewPrivileges=yes`.
- **`sudo-safeguard`** governs the explicit host-elevation lane when a developer or host-maintenance workflow legitimately needs root administration (`apt`, `systemctl`, host networking, Docker maintenance) — ensuring every `sudo` command passes deterministic Stage 0 / Stage 0.5 AST checks, circuit-breaker rate limits, Conformal Risk Control System 1 routing, and System 2 semantic auditing.

```mermaid
flowchart TD
    A["AI Coding Agent / Developer Workflow"] --> B{"Needs host root?"}
    B -->|"No (99% of coding & tests)"| C["Unprivileged Agent Sandbox<br/>(OpenShell / nono / sandbox-runtime / Codex)<br/>Landlock + seccomp + bwrap + NoNewPrivileges=yes<br/>Isolated FS, egress proxy, secret-free env"]
    B -->|"Yes (explicit host admin)"| D["Host Elevation Boundary: sudo / sudoedit<br/>Defaults timestamp_timeout=0"]
    D --> E["sudo-safeguard PAM Gate (/etc/pam.d/sudo)<br/>1. Stage 0 Self-Protect + deny_untrusted_script_owner<br/>2. Stage 0.5 Bash AST + Write-Sink + Remote-Exec + BiDi Guard<br/>3. Per-UID/TTY Session Circuit Breaker<br/>4. Subordinate Declarative policy_rules<br/>5. CRC System 1 ONNX -> System 2 Qwen3.5 GGUF"]
    E -->|"ALLOW"| F["Approved Execution<br/>+ Optional sudo-rs seccomp() NOEXEC<br/>on diagnostic commands"]
    E -->|"WARN / DENY / Breaker"| G["Human Approval Fallback<br/>pam_u2f (FIDO2 touch + UV) or<br/>WebAuthn/ntfy (headless) -> Password (zero lockout)"]
```

### Concrete Sandbox Pairing Patterns

| Unprivileged Sandbox | License | How It Protects Day-to-Day Agent Work | How to Pair with `sudo-safeguard` |
| --- | --- | --- | --- |
| **`OpenShell`** (`ai-openshell/openshell`, CNCF Sandbox) | Apache-2.0 | Out-of-band Gateway + Supervisor compiling `policy.yaml` (OPA/Rego) and Cedar (SMT-verified least-privilege policies) into Linux Landlock + seccomp BPF + network egress proxy. | Run autonomous coding agents inside `OpenShell` with `NoNewPrivileges=yes` so workspace code cannot invoke `sudo` at all. Reserve host-side `sudo-safeguard` (with `examples/policy.strict.json`) strictly for explicit host-operator administration outside the sandbox. |
| **`nono`** (`nolabs-ai/nono`) | Apache-2.0 | Container-free Landlock + seccomp confinement on Linux with proxy credential injection so agent processes never see raw API keys in environment variables. | Keep untrusted repo execution inside `nono` (zero host secrets, read-only outside project dir). On the host account, enable `"deny_untrusted_script_owner": true` in `sudo-safeguard` so an agent cannot stage a mutable script inside its writable workspace and trick a host `sudo` call into running it. |
| **`sandbox-runtime` (`srt`)** (`anthropics/sandbox-runtime`) | Apache-2.0 | Lightweight `bwrap` + seccomp + Landlock wrapper enforcing per-command filesystem and network allowlists for tool calls. | Confine unprivileged shell tools with `srt`. When an operator explicitly elevates outside `srt` for system maintenance, `sudo-safeguard` inspects every `sudo` invocation independently at `/etc/pam.d/sudo` — impossible to bypass with harness flags or subshells. |
| **OpenAI `Codex` CLI** (`openai/codex`) | Apache-2.0 | Harness-level `tree-sitter-bash` AST splitting + Starlark `execpolicy` (`prefix_rule`) + Landlock/seccomp/`bwrap` workspace sandbox. | Keep `Codex` sandboxed for routine builds and tests. For escalated host commands that exit the sandbox to invoke `sudo`, `sudo-safeguard` provides an independent, harness-agnostic OS enforcement boundary (covering `Codex`, other CLI agents, and interactive terminals uniformly) with full script, `stdin_is_pipe`, and `env_overrides` visibility. |

> **Key Security Rule:** Never grant an unprivileged sandboxed process a bridge to invoke `sudo` automatically without `sudo-safeguard` in `"mode": "enforce"`, `"deny_untrusted_script_owner": true`, and strict circuit-breaker thresholds enabled.

---

## 2. Hardened Policy Template (`examples/policy.strict.json`)

For hosts running autonomous developer agents or exposed to untrusted repositories, start from [`examples/policy.strict.json`](../examples/policy.strict.json) instead of the permissive default `policy.example.json`:

1. **Close Practical User-Script TOCTOU (`"deny_untrusted_script_owner": true`):**
   Because PAM executes before `sudo` calls `execve()`, a concurrent process owned by the same user could race to rewrite a user-owned script after PAM approval. Setting `"deny_untrusted_script_owner": true` makes Stage 0 deterministically block passwordless auto-approval for any inspected script whose `owner_uid != 0` or that resides inside a user-writable directory. Place vetted administrative scripts in a root-owned directory such as `/usr/local/sbin` (`0755 root:root`, files `0755 root:root`).
2. **Tight Per-UID/TTY Session Circuit Breaker:**
   `examples/policy.strict.json` sets `"circuit_breaker_consecutive_denies": 2`, `"circuit_breaker_window_denies": 6` within `600` seconds, and a `600`-second cooldown. If a compromised agent iteratively probes for evasion bypasses, auto-approval locks down immediately (`stage="circuit_breaker"`) for that `(user, tty)` session until the cooldown expires, a human completes password authentication, or root runs `sudo sudo-safeguard-ctl reset-breaker`.
3. **Explicit User Allowlist (`allow_users` vs `allow_groups`):**
   Replace broad group membership (`"allow_groups": ["sudo", "wheel"]`) with explicit `"allow_users": ["ops"]` (your actual operator username) so unrelated service or guest accounts cannot trigger passwordless approval.
4. **Subordinate Declarative `policy_rules`:**
   Operator `policy_rules` (`allow`, `warn`, `deny` matching `binary`, `argv_prefix`, and optional `cwd_prefix`) are evaluated **strictly after** immutable Stage 0 self-protection, Stage 0.5 Bash AST/write-sink/remote-exec/Unicode checks, and the session circuit breaker. An operator `"action": "allow"` rule can **never** override a Stage 0/0.5 hard-block (for example, `tee /etc/apt/apt.conf.d/*`, `rm -rf /etc/*`, `LD_PRELOAD`, or `curl | sh` remain hard-blocked even if a broad allow rule matches the binary).
5. **Protected Hardening Configs:**
   `examples/policy.strict.json` adds `/etc/Yubico`, `/etc/polkit-1/rules.d`, and `/etc/doas.conf` to `protected_paths` so `sudo-safeguard` protects your secondary authentication and multi-elevator configs alongside `/etc/pam.d` and `/etc/sudoers*`.

Validate before installing:

```bash
sudo install -m 0640 -o root -g sudo-safeguard examples/policy.strict.json /opt/sudo-safeguard/policy.json
# Edit allow_users and model paths to match your host, then validate:
sudo sudo-safeguard-ctl check-config --verify-artifacts
sudo systemctl restart sudo-safeguard.service
```

---

## 3. Post-Approval Confinement: `sudo-rs` `seccomp()` `NOEXEC`

By default, once `sudo-safeguard` approves a command, the binary runs as root and can call `execve()` to spawn child processes. On hosts running **`sudo-rs`** (default on Ubuntu 25.10/26.04 and available on other Linux distributions), the sudoers `NOEXEC:` tag enforces a **kernel `seccomp()` BPF filter** blocking child `execve()`/`execveat()` syscalls — closing GTFOBins child-shell escapes even for statically linked Go, Rust, or C binaries (unlike classic `sudo.ws`, whose `LD_PRELOAD`-based `NOEXEC` does not affect static binaries).

Use [`examples/sudoers-noexec.example`](../examples/sudoers-noexec.example) to apply `NOEXEC:` selectively to read-only diagnostic commands (`cat`, `head`, `tail`, `stat`, `ls`, `grep`, `df`, `du`, `free`, `ss`, `ip`, `lsblk`, `journalctl --no-pager`, `systemctl --no-pager status`):

```bash
sudo install -m 0440 -o root -g root examples/sudoers-noexec.example /etc/sudoers.d/95-sudo-safeguard-noexec
sudo visudo -c
```

- **Keep `/etc/sudoers.d/90-sudo-safeguard` intact** (`Defaults timestamp_timeout=0`) so every command re-enters PAM.
- **Do not apply `NOEXEC:` to `ALL`:** package managers (`apt`, `dnf`), scripts, and build tools legitimately invoke `execve()`.

---

## 4. Hardware Touch (`pam_u2f`) & Headless Out-of-Band Approval

When `sudo-safeguard` returns `WARN` or `DENY` (or when the circuit breaker trips), PAM falls through to the next authentication line in `/etc/pam.d/sudo`. On interactive workstations, typing a password is fine — but for **headless AI agents** or **automated SSH workflows**, a TTY password prompt stalls (and you must never store your Linux password in an agent's environment or prompt).

[`examples/pam-sudo-u2f.example`](../examples/pam-sudo-u2f.example) demonstrates two clean PAM stacking patterns directly beneath `sudo-safeguard`:

1. **Local Workstation — FIDO2 Hardware Key (`Yubico/pam-u2f`, BSD-2-Clause):**
   ```text
   auth sufficient pam_exec.so quiet /opt/sudo-safeguard/pam_sudo_safeguard_helper.py
   auth sufficient pam_u2f.so authfile=/etc/Yubico/u2f_keys cue userverification=1
   @include common-auth
   ```
   - `cue` displays a touch prompt when escalated.
   - `userverification=1` requires FIDO2 PIN or biometric verification (not mere presence touch).
   - Storing key mappings in root-owned `/etc/Yubico/u2f_keys` (`0644 root:root`) prevents an unprivileged compromised process from appending a rogue key under `~/.config/Yubico/u2f_keys`.
   - **Critical Warning:** **Never** pass `nouserok` alongside `auth sufficient pam_u2f.so`; doing so makes `pam_u2f` succeed immediately for any account without a registered key.

2. **Headless AI Agents / Remote SSH — Out-of-Band WebAuthn / `ntfy` Approval:**
   Stack an out-of-band PAM approver (such as Apache-2.0 `sudo-approve` or an equivalent root-owned `pam_exec` WebAuthn/`ntfy` helper) between `sudo-safeguard` and standard password auth:
   ```text
   auth sufficient pam_exec.so quiet /opt/sudo-safeguard/pam_sudo_safeguard_helper.py
   auth sufficient pam_exec.so quiet /usr/local/bin/sudo-approve-pam
   @include common-auth
   ```
   Low-risk commands auto-approve in milliseconds via `sudo-safeguard`; risky `WARN`/`DENY` commands send a push prompt to the operator's phone/browser for cryptographic WebAuthn confirmation; and standard password auth at the bottom preserves zero lockout.

---

## 5. Multi-Elevator Coverage (`run0`, Polkit, `OpenDoas`, `su`)

`sudo-safeguard` hooks `/etc/pam.d/sudo`. If a host exposes **other privilege-elevation paths** that grant passwordless root access, a compromised agent can bypass `sudo` entirely. Starting in v1.1, `sudo-safeguard-ctl check-config` emits non-fatal advisory warnings whenever alternative elevators are detected on the host.

Audit and lock down every alternative elevator on your system:

| Alternative Elevator | Bypass Risk | Recommended Hardening |
| --- | --- | --- |
| **`systemd run0`** (`/usr/bin/run0`, `/etc/pam.d/systemd-run0`) | Ships with systemd v256+ (including Ubuntu 26.04). Elevates via PID 1 transient units + Polkit rather than `/etc/pam.d/sudo`. | Do **not** point `/etc/pam.d/systemd-run0` blindly at `pam_sudo_safeguard_helper.py` (the helper expects `sudo`/`sudoedit` CLI conventions). Instead, keep `run0` strictly password/Polkit-gated (`AUTH_ADMIN`) and ensure no custom Polkit rule grants `polkit.Result.YES` for `org.freedesktop.systemd1.manage-units` to agent accounts. |
| **Polkit & `pkexec`** (`/etc/polkit-1/rules.d/`, `/usr/bin/pkexec`) | Broad `.rules` files returning `polkit.Result.YES` allow silent root execution or service mutation via D-Bus without touching `sudo`. | Inspect all files in `/etc/polkit-1/rules.d/` and `/usr/share/polkit-1/rules.d/`. Remove broad passwordless rules for agent/operator accounts, require `polkit.Result.AUTH_ADMIN`, and include `/etc/polkit-1/rules.d` in `protected_paths` (already blocked at Stage 0.5 for write sinks). |
| **`OpenDoas`** (`/usr/bin/doas`, `/etc/doas.conf`) | Any `permit nopass` entry in `/etc/doas.conf` completely bypasses `sudo` and `sudo-safeguard`. | Uninstall `opendoas` if unused, or remove all `nopass` / `persist` rules from `/etc/doas.conf` and add `/etc/doas.conf` to `protected_paths`. |
| **`su` & Interactive `sudo -i` / `sudo -s`** | Direct root shell escalation bypasses per-command auditing once inside the shell. | Keep `/etc/pam.d/sudo-i` and `/etc/pam.d/su` unhooked; lock the direct root password (`sudo passwd -l root`) where appropriate; verify `Defaults timestamp_timeout=0` remains active in `/etc/sudoers.d/90-sudo-safeguard`. |

Run the built-in multi-elevator audit and verify your configuration after any hardening change:

```bash
sudo sudo-safeguard-ctl check-config --verify-artifacts
sudo-safeguard-ctl explain -- tee /etc/apt/apt.conf.d/99test
```

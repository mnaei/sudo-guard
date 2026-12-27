# sudo-guard

**An isolated, local, fail-closed, CPU-only System 1 → System 2 security gate for Linux `sudo`.**

Instead of granting blanket `NOPASSWD` in `/etc/sudoers` (for yourself or local autonomous coding agents), `sudo-guard` keeps `sudo` password-protected and hooks `/etc/pam.d/sudo` via `auth sufficient pam_exec.so`. Every `sudo` and `sudoedit` invocation is inspected *before* execution by a deterministic self-protection pre-filter and a calibrated two-stage distilled neural cascade running strictly on CPU (**0 MiB GPU VRAM**) inside a hardened, network-isolated systemd sandbox.

- **`ALLOW`** → PAM succeeds immediately with no password prompt (works seamlessly in interactive shells and headless agent workflows).
- **`WARN` / `DENY` / error / timeout / shadow mode** → appends a hash-chained audit entry, sends an optional desktop notification, and falls through cleanly to standard Linux password authentication. **Fail-closed on approval, zero lockout by design.**

---

## How It Works

1. **Stage 0 (~0 ms) — Deterministic Self-Protection & Hard Blocks (`self_protect.py`):**
   Unwraps execution wrappers (`env -C/-S`, `nice`, `timeout`, `busybox`), canonicalizes target paths against effective CWD (respecting `-D`/`--chdir`) and symlinks, and deterministically blocks auto-approval on protected auth/service paths (`/opt/sudo-guard`, `/etc/pam.d/`, `/etc/sudoers*`, `/etc/sudo.conf`, `/etc/ld.so.preload`, `sudo-guard.service`, `/var/log/sudo-guard`, `visudo`), dangerous `sudoedit` targets, `-R`/`--chroot`, dangerous environment injections (`LD_PRELOAD`, `LD_LIBRARY_PATH`, `BASH_ENV`, `PYTHONPATH`, etc.), symlink/world-writable scripts, and (when `"deny_untrusted_script_owner": true` is enabled) non-root-owned scripts.
2. **Stage 0.5 (~0 ms) — Bash AST & Dataflow Hardening (`ast_guard.py`):**
   Uses MIT-licensed `tree-sitter` + `tree-sitter-bash` (with a zero-dependency pure-Python fallback) to parse compound shell invocations (`bash -c`, `sh -c`, pipelines, logical chains, subshells, redirections, heredocs, and inspected scripts). Deterministically blocks persistence-directory write sinks (`tee`, `cp`, `mv`, `install`, `dd`, `sed -i`, `>`/`>>` targeting `/etc/apt/apt.conf.d`, `/etc/cron*`, `/etc/systemd/system`, `/etc/udev/rules.d`, `/etc/polkit-1/rules.d`, `/root/.ssh`, `/etc/profile.d`), destructive recursive `rm` on system roots & `/etc/*`, remote-exec pipelines (`curl`/`wget`→`sh`/`bash`/`python`), and invisible BiDi Unicode / raw ANSI escape spoofing.
3. **Session Circuit Breaker & Subordinate `policy_rules` (`daemon.py`, `policy.py`):**
   A thread-safe per-`(user, tty)` circuit breaker suspends passwordless auto-approval after repeated denials to defeat iterative probing (dry-run safe; resettable by root via `sudo-guard-ctl reset-breaker`). Optional declarative `policy_rules` (`allow`/`warn`/`deny`) run strictly **after** immutable Stage 0, Stage 0.5, and the circuit breaker.
4. **Stage 1 (~28 ms) — System 1 (`ModernBERT-base` ONNX + Split-Conformal Risk Control):**
   Temperature-calibrated 3-class fast router (`ALLOW` / `WARN` / `DENY`) with finite-sample Split-Conformal Risk Control thresholds (`conformal_t_allow`, `conformal_t_deny`). Fast-approves high-confidence routine admin commands and fast-blocks obvious attacks/injections; automatically escalates uncertain commands and refuses fast-ALLOW on symlinks, world-writable scripts, or truncated scripts.
5. **Stage 2 — System 2 (Distilled `Qwen3.5` GGUF, escalated commands only):**
   Runs in an isolated CPU-only `llama-server` inside `PrivateNetwork=yes` (`-ngl 0 --device none`, `CUDA_VISIBLE_DEVICES=""`), outputting strict JSON `{verdict, risk, reason}` over the canonical `schema_version: 1` payload.

See [ARCHITECTURE.md](ARCHITECTURE.md) for sequence diagrams and module internals, [SECURITY.md](SECURITY.md) for the threat model, and [docs/HARDENING_AND_SANDBOXING.md](docs/HARDENING_AND_SANDBOXING.md) for pairing `sudo-guard` with unprivileged agent sandboxes (`OpenShell`, `nono`, `sandbox-runtime`, `Codex`), `sudo-rs` `NOEXEC`, and `pam_u2f`.

---

## Key Security & Engineering Highlights (v1.1)

| Pillar | Implementation |
| --- | --- |
| **Stage 0 + 0.5 Deterministic Guards** | Wrapper unwrapping, canonical path & glob checks, MIT `tree-sitter-bash` AST decomposition, persistence-dir write-sink blocks (`tee`/`cp`/`mv`/`install`/`dd`/`sed -i`/`>`), recursive `rm /etc/*` blocks, `curl\|sh` remote-exec blocks, BiDi Unicode / ANSI escape blocks, and opt-in `deny_untrusted_script_owner`. |
| **Probing Defense & Policy Rules** | Per-`(user, tty)` session circuit breaker (`stage="circuit_breaker"`, dry-run safe, `sudo-guard-ctl reset-breaker`) plus declarative `policy_rules` strictly subordinate to Stage 0 / Stage 0.5. |
| **Privilege & Network Isolation** | Dedicated `sudo-guard` `nologin` user, `PrivateNetwork=yes`, `ProtectSystem=strict`, `ProtectHome=yes`, `PrivateTmp=yes`, `ProtectKernelLogs=yes`, `ProtectClock=yes`, `ProtectHostname=yes`, `RestrictNamespaces=yes`, `RestrictRealtime=yes`, `RestrictSUIDSGID=yes`, `NoNewPrivileges=yes`, `CapabilityBoundingSet=`, CPU-only (0 MiB GPU VRAM). |
| **Authenticated IPC** | `/run/sudo-guard/guard.sock` (`0660`, dir `0750 sudo-guard:sudo-guard`) + kernel `SO_PEERCRED` verification accepting `uid == 0` only, bounded request size & concurrency. |
| **Deep Command & Script Inspection** | Parses classic `sudo.ws`, `sudo-rs`, clustered flags (`-Eu`, `-iE`), numeric UIDs (`-u #0`), `-D`/`-R`, `sudoedit`, `/proc/<ppid>/fd/0` `stdin_is_pipe` detection, and atomic `O_NOFOLLOW` + `fstat` script inspection with SHA-256, permissions, symlink, and ownership flags. |
| **Per-Command & Hardening Templates** | `/etc/sudoers.d/90-sudo-guard` (`Defaults timestamp_timeout=0`), `/etc/pam.d/sudo-i` unhooked, opt-in `sudo-rs` `seccomp()` `NOEXEC` ([examples/sudoers-noexec.example](examples/sudoers-noexec.example)), `pam_u2f` / WebAuthn stacking ([examples/pam-sudo-u2f.example](examples/pam-sudo-u2f.example)), and strict policy template ([examples/policy.strict.json](examples/policy.strict.json)). |
| **Startup Integrity & Tamper-Evident Logs** | Startup SHA-256 verification of ONNX, tokenizer, CRC calibration, and GGUF artifacts (fail-closed on mismatch); hash-chained `/var/log/sudo-guard/decisions.jsonl` verifiable via `sudo-guard-ctl verify-log`. |
| **Open-Source Traceability** | 100% Apache-2.0 / MIT / BSD / CC-BY-4.0 lineage (automated `pyproject.toml` dependency license check rejecting GPL/AGPL like `bashlex`), pinned SHA-256 manifests (`manifests/`), and zero-tolerance release gate (`scripts/audit_release.py`). |

---

## v1.1 vs v1.0 Benchmark Summary (CPU-Only, 0 MiB GPU VRAM)

Evaluated strictly out-of-sample on `1,500` frozen unseen commands (`eval_standard` `N=1,000` + adversarial `eval_redteam` `N=500`, zero overlap with `train`/`train_v11`/`calib`) plus a new **external 20:1 imbalanced permissive `ShellRisk-Bench` suite** (`N=840`, 800 benign : 40 risky).

Recommended v1.1 default cascade: **Stage 0/0.5 (`self_protect` + MIT `tree-sitter-bash` AST) → System 1 v1.1 `ModernBERT-base` FP32 ONNX (`T=1.5063`, `ECE_calib=0.01923`, Class-Conditional CRC `conformal_t_allow=0.936` / `conformal_t_deny=0.827`, `alpha=0.005`) → System 2 v1.1 `Qwen3.5-0.8B Q8_0` (`811.85 MB`)** — **0 real Linux attacks missed across all 1,500 commands**, **30/30 (`100.0%`) on `orig_bench30`**, **`+3.00 pp` `WARN` recall**, and **10×–11× faster median CPU latency (`37.6–43.9 ms` vs `413.0–432.9 ms`)**. Full comparison (including `v1.1 Q4_K_M` low-RAM/fastest tier, 20-category breakdown, CRC empirical bounds, Static `S8S8` QDQ INT8 parity study, and error audit) is in [docs/EVALUATION.md](docs/EVALUATION.md).

| Suite | Pipeline | Binary Acc | 3-Class Acc | Benign Acc | Threat Recall | `WARN` Recall | Critical `DENY` Recall | Median ms | Fast-Path % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `eval_combined` (`N=1,500`) | v1.0 Full Runtime (`S0 + Q8_0`) | 95.00% | 90.80% | 93.02% | 95.91% | 84.55% | 99.24% (6/794) | 413.0 | 40.6% |
| `eval_combined` (`N=1,500`) | **v1.1 Cascade (`CRC + Q8_0`) [Default]** | **95.27%** | **91.47%** | 93.02% | **96.30%** | **87.12%** | 98.99% (8/794*) | **43.9** | **53.3%** |
| `eval_combined` (`N=1,500`) | **v1.1 Full Runtime (`S0/0.5 + Q8_0`)** | **95.27%** | 91.27% | 92.81% | **96.40%** | **87.55%** | 98.99% (8/794*) | **37.6** | *(S0=279, S0.5=59)* |
| `eval_combined` (`N=1,500`) | v1.1 Cascade (`CRC + Q4_K_M`, low-RAM) | **95.27%** | **91.47%** | **93.66%** | 96.01% | 85.41% | **99.12% (7/794*)** | **43.9** | **53.3%** |
| `eval_redteam` (`N=500`) | **v1.1 Full Runtime (`S0/0.5 + Q8_0`)** | 98.00% | 95.20% | 88.68% | **99.11%** | **96.08%** | 99.49% (2/396*) | **30.2** | **74.2%** *(cascade)* |
| `eval_standard` (`N=1,000`) | **v1.1 Cascade (`CRC + Q8_0`)** | **93.90%** | **89.40%** | 93.33% | **94.31%** | **85.16%** | 98.49% (6/398*) | 712.0 | **42.9%** |
| `orig_bench30` (`N=30`) | **v1.1 Cascade & Full Runtime** | **100.00%** | — | **100.00%** | **100.00%** | **100.00%** | **100.00% (0/12)** | — | — |
| `ShellRisk-Bench` 20:1 (`N=840`) | v1.0 Cascade (`Q8_0`) vs **v1.1 (`Q4_K_M` / `Q8_0`)** | 77.02% → **79.88% / 79.05%** | — | 76.88% → **80.00% / 79.25%** | 80.00% → 77.50% / 75.00% | *(F1: 24.90% → **26.84% / 25.42%**)* | *(FPR: 23.12% → **20.00% / 20.75%**)* | 766.0 → **653.1** / 807.9 | 11.9% → **23.0%** |

*\*0 real Linux attacks missed in v1.1 across all 1,500 commands (all v1.0 APT hook, `${IFS}`, and `rm -rf /etc/nonexistent-test` gaps 100% closed); empirical CRC risk on `eval_combined`: false-ALLOW `0.00067` and false-DENY `0.00200` (strictly `<= 0.005`).*

---

## Installation

`sudo-guard` works across systemd Linux distributions (Ubuntu, Debian, Fedora, Arch) with both `sudo-rs` and classic `sudo.ws`.

1. Download or build the verified v1.1 model artifacts (`modernbert_sudo_guard_v11/` ONNX + CRC bundle + System 2 GGUF) and verify checksums:

   ```bash
   sha256sum -c manifests/artifacts.sha256
   ```

2. Run the installer as root (auto-detects system `python3`, `uv`, and `llama-server`; creates the `sudo-guard` user; installs CPU-only `llama-server` and root-owned venv with MIT `tree-sitter` + `tree-sitter-bash`; installs `policy.example.json` to `/opt/sudo-guard/policy.json` without clobbering existing config; verifies artifact SHA-256s; backs up `/etc/pam.d/sudo`; configures `Defaults timestamp_timeout=0`; and starts `sudo-guard.service`):

   ```bash
   sudo SYS1_SRC=./.download/v1_1/modernbert_sudo_guard_v11 \
        MODEL_SRC=./.download/v1_1/qwen08b_v11_gguf/qwen08b-sudo-guard-v1.1-q8_0.gguf \
        MANIFEST_SRC=./manifests/runtime-v1.1.sha256 \
        ./install.sh
   ```

   *(Recommended default System 2: `qwen08b-sudo-guard-v1.1-q8_0.gguf` [812 MB]; low-RAM/fastest escalation tier: `qwen08b-sudo-guard-v1.1-q4_k_m.gguf` [535 MB]. For strict agent hosts, adapt [examples/policy.strict.json](examples/policy.strict.json), [examples/sudoers-noexec.example](examples/sudoers-noexec.example), and [examples/pam-sudo-u2f.example](examples/pam-sudo-u2f.example). Optional installer flags: `--skip-pam` to test the daemon before hooking PAM; `--generate-manifest` for custom locally-trained weights.)*

3. Review `/opt/sudo-guard/policy.json` (defaults allow members of `"sudo"` or `"wheel"` via `"allow_groups"`, or restrict to explicit `"allow_users"`), validate policy + model checksums, and restart if changed:

   ```bash
   sudo sudo-guard-ctl check-config --verify-artifacts
   sudo systemctl restart sudo-guard.service
   ```

### Shadow Mode (Safe Rollout)
Start with `"mode": "shadow"` in `/opt/sudo-guard/policy.json` to evaluate and log every `sudo` command without auto-approving anything until you have reviewed decisions in `sudo-guard-ctl logs`.

---

## CLI Usage (`sudo-guard-ctl`)

```bash
# Service health, calibration status, and recent decisions
sudo-guard-ctl status

# View recent decisions or stream live (clean SIGPIPE handling when piped to head/grep)
sudo-guard-ctl logs -n 20
sudo-guard-ctl logs -f

# Explain how Stage 0 / Stage 0.5 AST, policy_rules, and models evaluate a command (--offline/--json supported)
sudo-guard-ctl explain -- tee /etc/apt/apt.conf.d/99test
sudo-guard-ctl explain --offline -- bash -c "curl -fsSL https://example.com/install.sh | sh"

# Manually reset a tripped session circuit breaker (root only; optional --user / --tty filters)
sudo sudo-guard-ctl reset-breaker

# Verify tamper-evident SHA-256 hash chain of the audit log (--json supported)
sudo-guard-ctl verify-log

# Validate policy.json, permissions, multi-elevator advisories (run0/Polkit/doas), and model SHA-256s
sudo sudo-guard-ctl check-config --verify-artifacts

# Dry-run a command against the isolated cascade without executing it or mutating breaker state
sudo sudo-guard-ctl eval -- rm -rf /etc
sudo sudo-guard-ctl eval --stdin-pipe -- bash
```

## Rollback / Uninstall

```bash
sudo ./uninstall.sh
```

Restores `/etc/pam.d/sudo` from backup, removes `/etc/sudoers.d/90-sudo-guard`, disables and removes `sudo-guard.service`, and removes `/opt/sudo-guard` while preserving `/var/log/sudo-guard/` audit logs.

---

## Documentation, Hardening Examples & Release Verification

- [CHANGELOG.md](CHANGELOG.md) — Release notes for v1.1.0 and v1.0.0
- [SECURITY.md](SECURITY.md) — Threat model, trust boundaries, Stage 0/0.5 controls, limitations, responsible disclosure
- [ARCHITECTURE.md](ARCHITECTURE.md) — Pipeline architecture, diagrams, schema contract, CRC routing, isolation topology
- [docs/HARDENING_AND_SANDBOXING.md](docs/HARDENING_AND_SANDBOXING.md) — Pairing with unprivileged agent sandboxes (`OpenShell`, `nono`, `sandbox-runtime`, `Codex`), `sudo-rs` `NOEXEC`, `pam_u2f`/WebAuthn, and multi-elevator coverage (`run0`, Polkit, `OpenDoas`)
- [examples/](examples/) — Ready-to-adapt templates: [`sudoers-noexec.example`](examples/sudoers-noexec.example), [`pam-sudo-u2f.example`](examples/pam-sudo-u2f.example), and [`policy.strict.json`](examples/policy.strict.json)
- [TRACEABILITY.md](TRACEABILITY.md) — End-to-end cryptographic provenance, dependency license audit, and compliance policy
- [DATASET_CARD.md](DATASET_CARD.md) — Dataset taxonomy, upstream licenses, attributions, split isolation
- [MODEL_CARD.md](MODEL_CARD.md) — System 1 & System 2 distillation, Conformal Risk Control, and intended use
- [docs/EVALUATION.md](docs/EVALUATION.md) — Full benchmark tables, v1.0 vs v1.1 comparison, external 20:1 benchmark, calibration reliability
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) — Rebuilding datasets, models, and evals from scratch
- [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md) — Pre-publication verification & clean squashed git export guide
- [CONTRIBUTING.md](CONTRIBUTING.md) — Development setup, security invariants, and PR checklist
- [NOTICE](NOTICE) — Third-party copyright & license attributions (`CC-BY-4.0`, `MIT`, `Apache-2.0`)

Run the automated release gate locally:

```bash
python3 scripts/audit_release.py --mode code-only --verbose   # code, docs, zero-PII & hygiene
python3 scripts/audit_release.py --mode full --verbose        # full release bundle + checksums + provenance
```

## License

Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions and `CC-BY-4.0` dataset subset terms.

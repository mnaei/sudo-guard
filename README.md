# sudo-safeguard

[![CI](https://github.com/mnaei/sudo-safeguard/actions/workflows/ci.yml/badge.svg)](https://github.com/mnaei/sudo-safeguard/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.1.1%20(WIP)-f59e0b?style=flat)](https://github.com/mnaei/sudo-safeguard/releases/tag/v0.1.1)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-38bdf8?style=flat)](LICENSE)
[![GPU VRAM](https://img.shields.io/badge/GPU%20VRAM-0%20MiB%20(CPU--only)-22c55e?style=flat)](#benchmark-summary-cpu-only-0-mib-gpu-vram)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-sudo--safeguard--v1--models-ffd21e?style=flat)](https://huggingface.co/mnaei/sudo-safeguard-v1-models)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-sudo--safeguard--v1--dataset-ffd21e?style=flat)](https://huggingface.co/datasets/mnaei/sudo-safeguard-v1-dataset)

> [!WARNING]
> **Work in Progress (`v0.1.1`) — Experimental & Not Tested for Production:** `sudo-safeguard` is an early-stage project under active development and has **not** been battle-tested for production environments. Please start in `"mode": "shadow"`, read the [Honest Threat Model](#honest-threat-model-read-first) and [SECURITY.md](SECURITY.md), and **share bug reports, bypass findings, or testing feedback** via GitHub Issues and PRs — community testing and critiques are warmly welcomed!

**An isolated, local, fail-closed, CPU-only System 1 → System 2 security gate for Linux `sudo`.**

If you run local AI coding agents (or heavy dev workflows) on Linux, you've probably hit the same frustrating tradeoff: **type your `sudo` password 30 times a day, or grant `NOPASSWD: ALL`** and hope an agent — or an indirect prompt injection — never runs the wrong command.

`sudo-safeguard` takes a middle path: keep `sudo` password-protected, hook `/etc/pam.d/sudo` via `auth sufficient pam_exec.so`, and inspect every `sudo` and `sudoedit` invocation *before* execution using deterministic Bash AST guards plus a calibrated two-stage distilled neural cascade running strictly on CPU (**0 MiB GPU VRAM**) inside a hardened, network-isolated systemd sandbox.

<p align="center">
  <img src="docs/assets/demo.gif" alt="sudo-safeguard v0.1.1 terminal demo showing 35ms auto-approve, Stage 0.5 AST blocks, explain, and hash-chained audit log verification" width="840" />
</p>

<p align="center">
  <sub>Recorded terminal session (also playable locally via <code>asciinema play <a href="docs/assets/demo.cast">docs/assets/demo.cast</a></code>).</sub>
</p>

---

## Honest Threat Model (Read First)

- **What `sudo-safeguard` IS — fail-closed risk reduction with zero lockout:**
  - **`ALLOW`** → PAM succeeds immediately with no password prompt (works seamlessly in interactive terminals and headless agent workflows).
  - **`WARN` / `DENY` / error / timeout / shadow mode** → appends a tamper-evident SHA-256 hash-chained audit entry, sends an optional desktop notification, and falls through cleanly to standard Linux password authentication.
- **What `sudo-safeguard` is NOT — an unbreakable root sandbox:**
  - No ML classifier (or static shell parser) is a substitute for least-privilege `/etc/sudoers`, unprivileged agent sandboxes, or hardware-backed authentication. Treat `sudo-safeguard` as an auditable friction-and-risk reduction layer that fails closed to your real password whenever anything looks risky, ambiguous, or tampered with.
  - Read the full threat model, known bypass surfaces, and trust boundaries in [SECURITY.md](SECURITY.md), and see [docs/HARDENING_AND_SANDBOXING.md](docs/HARDENING_AND_SANDBOXING.md) for layering `sudo-safeguard` with unprivileged sandboxes (`OpenShell`, `nono`, `sandbox-runtime`, `Codex`), `sudo-rs` `seccomp()` `NOEXEC`, and FIDO2 `pam_u2f`.

---

## How It Works

```text
sudo <cmd> ──► PAM pam_exec.so ──► SO_PEERCRED (uid==0) ──► sudo-safeguardd (PrivateNetwork=yes, 0 MiB VRAM)
                                                               │
  ┌────────────────────────────────────────────────────────────┘
  ▼
Stage 0   (~0 ms)  Self-protection, wrapper unwrap, canonical path/glob & symlink/script-owner checks
  ▼
Stage 0.5 (~0 ms)  MIT tree-sitter-bash AST: persistence write sinks, destructive rm /etc/*, curl|sh, BiDi/ANSI
  ▼
Breaker   (~0 ms)  Per-(user, tty) session circuit breaker + optional subordinate policy_rules
  ▼
Stage 1   (~31 ms) System 1: ModernBERT-base FP32 ONNX + Class-Conditional Split-Conformal Risk Control (CRC)
  │                  ├─ P(ALLOW) >= 0.936 ──► fast-ALLOW  (PAM pass, 0 password prompts)
  │                  ├─ P(DENY)  >= 0.827 ──► fast-DENY   (fall back to real password)
  │                  └─ Uncertain         ──► escalate ↓
  ▼
Stage 2            System 2: Distilled Qwen3.5-0.8B GGUF (isolated CPU-only llama-server, strict JSON schema)
```

1. **Stage 0 (~0 ms) — Deterministic Self-Protection & Hard Blocks ([`self_protect.py`](src/sudo_safeguard/self_protect.py)):**
   Unwraps execution wrappers (`env -C/-S`, `nice`, `timeout`, `busybox`), canonicalizes target paths against effective CWD (respecting `-D`/`--chdir`) and symlinks, and deterministically blocks auto-approval on protected auth/service paths (`/opt/sudo-safeguard`, `/etc/pam.d/`, `/etc/sudoers*`, `/etc/sudo.conf`, `/etc/ld.so.preload`, `sudo-safeguard.service`, `/var/log/sudo-safeguard`, `visudo`), dangerous `sudoedit` targets, `-R`/`--chroot`, dangerous environment injections (`LD_PRELOAD`, `LD_LIBRARY_PATH`, `BASH_ENV`, `PYTHONPATH`, etc.), symlink/world-writable scripts, and (when `"deny_untrusted_script_owner": true` is enabled) non-root-owned scripts.
2. **Stage 0.5 (~0 ms) — Bash AST & Dataflow Hardening ([`ast_guard.py`](src/sudo_safeguard/ast_guard.py)):**
   Uses MIT-licensed `tree-sitter` + `tree-sitter-bash` (`0.012 ms` p50, with a zero-dependency pure-Python fallback) to parse compound shell invocations (`bash -c`, `sh -c`, pipelines, logical chains, subshells, redirections, heredocs, and inspected scripts). Deterministically blocks persistence-directory write sinks (`tee`, `cp`, `mv`, `install`, `dd`, `truncate`, `ln`, `chmod`, `chown`, `sed -i`/`w`, `perl -i`, `awk >`, `curl -o`, `wget -O/-P`, `tar -x -C`, `unzip -d`, `rsync`, `>`/`>>`/`<>`, inline interpreter writes targeting `/etc/apt/apt.conf.d`, `/etc/cron*`, `/etc/systemd/system`, `/etc/udev/rules.d`, `/etc/polkit-1/rules.d`, `/root/.ssh`, `/etc/profile.d`), destructive recursive `rm` on system roots & `/etc/*`, remote-exec pipelines/substitutions (`curl | sh`, `sh < <(curl ...)`, `sh <<< "$(curl ...)"`), and invisible BiDi Unicode / raw ANSI escape spoofing.
3. **Session Circuit Breaker & Subordinate `policy_rules` ([`circuit_breaker.py`](src/sudo_safeguard/circuit_breaker.py), [`policy.py`](src/sudo_safeguard/policy.py)):**
   A thread-safe per-`(user, tty)` circuit breaker suspends passwordless auto-approval after repeated denials to defeat iterative probing (dry-run safe; resettable by root via `sudo-safeguard-ctl reset-breaker`). Optional declarative `policy_rules` (`allow`/`warn`/`deny`) run strictly **after** immutable Stage 0, Stage 0.5, and the circuit breaker.
4. **Stage 1 (~31 ms) — System 1 (`ModernBERT-base` FP32 ONNX + Class-Conditional Split-Conformal Risk Control):**
   Temperature-calibrated 3-class fast router (`ALLOW` / `WARN` / `DENY`) using distribution-free finite-sample Split-Conformal Risk Control (`alpha = 0.005`, `conformal_t_allow = 0.936`, `conformal_t_deny = 0.827`). Fast-paths **53.3%** of combined unseen commands (**74.2%** on red-team attacks) and automatically escalates uncertain commands, symlinks, world-writable scripts, or truncated scripts.
5. **Stage 2 — System 2 (Distilled `Qwen3.5-0.8B` GGUF, escalated commands only):**
   Runs in an isolated CPU-only `llama-server` inside `PrivateNetwork=yes` (`-ngl 0 --device none`, `CUDA_VISIBLE_DEVICES=""`), outputting strict JSON `{verdict, risk, reason}` over the canonical `schema_version: 1` payload.

---

## Benchmark Summary (CPU-Only, 0 MiB GPU VRAM)

Evaluated strictly out-of-sample on `1,500` frozen unseen commands (`eval_standard` `N=1,000` + adversarial `eval_redteam` `N=500`, zero overlap with `train`/`train_v11`/`calib`) plus a new **external 20:1 imbalanced permissive `ShellRisk-Bench` suite** (`N=840`, 800 benign : 40 risky).

Recommended v1.1 default cascade: **Stage 0/0.5 (`self_protect` + MIT `tree-sitter-bash` AST) → System 1 v1.1 `ModernBERT-base` FP32 ONNX (`T=1.5063`, `ECE_calib=0.01923`, Class-Conditional CRC `conformal_t_allow=0.936` / `conformal_t_deny=0.827`, `alpha=0.005`) → System 2 v1.1 `Qwen3.5-0.8B Q8_0` (`811.85 MB`)** — **0 real Linux attacks missed across all 1,500 commands**, **30/30 (`100.0%`) on `orig_bench30`**, **`+3.00 pp` `WARN` recall**, and **10×–11× faster median CPU latency (`37.6–43.9 ms` vs `413.0–432.9 ms`)**. Full tables (including `Q4_K_M`, 20-category breakdown, CRC bounds, and error audits) are in [docs/EVALUATION.md](docs/EVALUATION.md).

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

## Engineering Honesty: Red-Team Findings & Rejected Experiments

We publish what failed and what our gates rejected alongside what shipped:

- **Two-Round Adversarial Red-Team Audit (8 Stage 0.5 Bypasses + Fallback DoS Closed Before Release):**
  Independent red-teaming against real GNU coreutils & bash uncovered **8 concrete Stage 0.5 bypass classes** in our initial `ast_guard.py` (val-less flags like `tee --output-error` / `install -Z`, clustered short flags like `cp -at` / `curl -fsSLo` / `wget -qO`, GNU `sed` `1w/path` & alternate delimiters, Perl 2-arg `open(">/etc/...")`, `cd --`/`pushd`, input-redirected process substitutions `sh < <(curl ...)`, `tree-sitter` `<>` redirects, and `tar -x -C`/`unzip -d` extraction sinks) plus an infinite-loop DoS on lone `&` in the pure-Python fallback tokenizer. Every finding was patched with regression tests across **both** `tree-sitter` and pure-Python fallback (**0/103 red-team bypasses**, **0 benign FPs**, **502/502 `pytest`** passing).
- **Static `S8S8` QDQ INT8 ONNX — Tested & Rejected (`93.0%` vs `>= 99.5%` Gate):**
  We tested per-channel symmetric static `S8S8` QDQ INT8 quantization (`268.49 MB`, 6 head/classifier nodes excluded) to shrink System 1. Because of ModernBERT's post-training GeGLU activation outliers, it scored `93.0%` parity (`927/1,000` on full `calib`, `max_prob_diff = 0.55394`), failing our strict `>= 99.5% & < 0.02` gate. We ship exact FP32 `model.onnx` (`600.44 MB`, **100/100** PyTorch parity, `max_prob_diff = 0.00131`) instead.
- **Verifiable-Reward Asymmetric GRPO — Tested & Rejected by Held-Out `calib` Gate:**
  Unlike v1.0's offline DPO (which collapsed benign accuracy from `90.4%` → `66.8%`), our balanced 80-step GRPO pass preserved benign accuracy identically (`91.38%`) and lifted `calib` DENY recall `+0.25%` (`96.80%`) and 3-class accuracy `+0.1%` (`85.5%`), but dipped 1 `WARN` row (`156` vs `157`). Because it did not clear our strict held-out `calib` acceptance gate, we kept the clean `WARN`-rebalanced SFT checkpoint.
- **100% Open, Auditable Lineage (Zero GPL, Zero PII, Full Checksums):**
  Every dependency (`tree-sitter`, `tree-sitter-bash`, `onnxruntime`, `tokenizers`, `numpy`), base model (`ModernBERT-base`, `Qwen3.5-0.8B`), and dataset row is strictly `Apache-2.0` / `MIT` / `BSD-3-Clause` / `CC-BY-4.0` — GPL packages (like `bashlex`) and Llama-restricted / unlicensed corpora are explicitly excluded and enforced by [`scripts/audit_release.py`](scripts/audit_release.py) and [`manifests/artifacts.sha256`](manifests/artifacts.sha256).

---

## Key Security & Hardening Architecture (v0.1.1)

| Pillar | Implementation |
| --- | --- |
| **Stage 0 + 0.5 Deterministic Guards** | Wrapper unwrapping, canonical path & glob checks, MIT `tree-sitter-bash` AST decomposition, persistence-dir write-sink blocks (`tee`/`cp`/`mv`/`install`/`dd`/`sed -i`/`>`/`tar -x -C`/`unzip -d`), recursive `rm /etc/*` blocks, `curl\|sh` remote-exec blocks, BiDi Unicode / ANSI escape blocks, and opt-in `deny_untrusted_script_owner`. |
| **Probing Defense & Policy Rules** | Per-`(user, tty)` session circuit breaker (`stage="circuit_breaker"`, dry-run safe, `sudo-safeguard-ctl reset-breaker`) plus declarative `policy_rules` strictly subordinate to Stage 0 / Stage 0.5. |
| **Privilege & Network Isolation** | Dedicated `sudo-safeguard` `nologin` user, `PrivateNetwork=yes`, `ProtectSystem=strict`, `ProtectHome=yes`, `PrivateTmp=yes`, `ProtectKernelLogs=yes`, `ProtectClock=yes`, `ProtectHostname=yes`, `RestrictNamespaces=yes`, `RestrictRealtime=yes`, `RestrictSUIDSGID=yes`, `NoNewPrivileges=yes`, `CapabilityBoundingSet=`, CPU-only (0 MiB GPU VRAM). |
| **Authenticated IPC** | `/run/sudo-safeguard/safeguard.sock` (`0660`, dir `0750 sudo-safeguard:sudo-safeguard`) + kernel `SO_PEERCRED` verification accepting `uid == 0` only, bounded request size & concurrency. |
| **Deep Command & Script Inspection** | Parses classic `sudo.ws`, `sudo-rs`, clustered flags (`-Eu`, `-iE`), numeric UIDs (`-u #0`), `-D`/`-R`, `sudoedit`, `/proc/<ppid>/fd/0` `stdin_is_pipe` detection, and atomic `O_NOFOLLOW` + `fstat` script inspection with SHA-256, permissions, symlink, and ownership flags. |
| **Per-Command & Hardening Templates** | `/etc/sudoers.d/90-sudo-safeguard` (`Defaults timestamp_timeout=0`), `/etc/pam.d/sudo-i` unhooked, opt-in `sudo-rs` `seccomp()` `NOEXEC` ([examples/sudoers-noexec.example](examples/sudoers-noexec.example)), `pam_u2f` / WebAuthn stacking ([examples/pam-sudo-u2f.example](examples/pam-sudo-u2f.example)), and strict policy template ([examples/policy.strict.json](examples/policy.strict.json)). |
| **Startup Integrity & Tamper-Evident Logs** | Startup SHA-256 verification of ONNX, tokenizer, CRC calibration, and GGUF artifacts (fail-closed on mismatch); hash-chained `/var/log/sudo-safeguard/decisions.jsonl` verifiable via `sudo-safeguard-ctl verify-log`. |

---

## Installation

`sudo-safeguard` works across systemd Linux distributions (Ubuntu, Debian, Fedora, Arch) with both `sudo-rs` and classic `sudo.ws`.

1. Download the verified v1.1 model artifacts from [`mnaei/sudo-safeguard-v1-models`](https://huggingface.co/mnaei/sudo-safeguard-v1-models) (or rebuild from scratch via [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)):

   ```bash
   hf download mnaei/sudo-safeguard-v1-models \
     --include "v1.1/modernbert_sudo_guard_v11/*" "v1.1/qwen08b-sudo-guard-v1.1-q8_0.gguf" \
     --local-dir ./models
   ```

2. Run the installer as root (auto-detects system `python3`, `uv`, and `llama-server`; creates the `sudo-safeguard` user; installs CPU-only `llama-server` and a root-owned venv with MIT `tree-sitter` + `tree-sitter-bash`; preserves existing `/opt/sudo-safeguard/policy.json`; verifies all 4 runtime artifact SHA-256 digests against [`manifests/runtime-v0.1.1.sha256`](manifests/runtime-v0.1.1.sha256); backs up `/etc/pam.d/sudo`; sets `Defaults timestamp_timeout=0`; and starts `sudo-safeguard.service`):

   ```bash
   sudo SYS1_SRC=./models/v1.1/modernbert_sudo_guard_v11 \
        MODEL_SRC=./models/v1.1/qwen08b-sudo-guard-v1.1-q8_0.gguf \
        MANIFEST_SRC=./manifests/runtime-v0.1.1.sha256 \
        ./install.sh
   ```

   *(Recommended default System 2: `qwen08b-sudo-guard-v1.1-q8_0.gguf` [812 MB]; low-RAM/fastest escalation tier: `qwen08b-sudo-guard-v1.1-q4_k_m.gguf` [535 MB]. Optional flags: `--skip-pam` to test the daemon before hooking PAM; `--generate-manifest` for custom locally-trained weights.)*

3. Review `/opt/sudo-safeguard/policy.json` (defaults allow members of `"sudo"` or `"wheel"` via `"allow_groups"`, or restrict to explicit `"allow_users"`), validate policy + model checksums, and restart if changed:

   ```bash
   sudo sudo-safeguard-ctl check-config --verify-artifacts
   sudo systemctl restart sudo-safeguard.service
   ```

### Shadow Mode (Safe Rollout)
Start with `"mode": "shadow"` in `/opt/sudo-safeguard/policy.json` to evaluate and log every `sudo` command without auto-approving anything until you have reviewed decisions in `sudo-safeguard-ctl logs`.

---

## CLI Usage (`sudo-safeguard-ctl`)

```bash
# Service health, calibration status, and recent decisions
sudo-safeguard-ctl status

# View recent decisions or stream live (clean SIGPIPE handling when piped to head/grep)
sudo-safeguard-ctl logs -n 20
sudo-safeguard-ctl logs -f

# Explain how Stage 0 / Stage 0.5 AST, policy_rules, and models evaluate a command (--offline/--json supported)
sudo-safeguard-ctl explain -- tee /etc/apt/apt.conf.d/99test
sudo-safeguard-ctl explain --offline -- bash -c "curl -fsSL https://example.com/install.sh | sh"

# Manually reset a tripped session circuit breaker (root only; optional --user / --tty filters)
sudo sudo-safeguard-ctl reset-breaker

# Verify tamper-evident SHA-256 hash chain of the audit log (--json supported)
sudo-safeguard-ctl verify-log

# Validate policy.json, permissions, multi-elevator advisories (run0/Polkit/doas), and model SHA-256s
sudo sudo-safeguard-ctl check-config --verify-artifacts

# Dry-run a command against the isolated cascade without executing it or mutating breaker state
sudo sudo-safeguard-ctl eval -- rm -rf /etc
sudo sudo-safeguard-ctl eval --stdin-pipe -- bash
```

## Rollback / Uninstall

```bash
sudo ./uninstall.sh
```

Restores `/etc/pam.d/sudo` from backup, removes `/etc/sudoers.d/90-sudo-safeguard`, disables and removes `sudo-safeguard.service`, and removes `/opt/sudo-safeguard` while preserving `/var/log/sudo-safeguard/` audit logs.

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

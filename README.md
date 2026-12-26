# sudo-guard

**An isolated, local, fail-closed, CPU-only System 1 → System 2 security gate for Linux `sudo`.**

Instead of granting blanket `NOPASSWD` in `/etc/sudoers` (for yourself or local autonomous coding agents), `sudo-guard` keeps `sudo` password-protected and hooks `/etc/pam.d/sudo` via `auth sufficient pam_exec.so`. Every `sudo` and `sudoedit` invocation is inspected *before* execution by a deterministic self-protection pre-filter and a calibrated two-stage distilled neural cascade running strictly on CPU (**0 MiB GPU VRAM**) inside a hardened, network-isolated systemd sandbox.

- **`ALLOW`** → PAM succeeds immediately with no password prompt (works seamlessly in interactive shells and headless agent workflows).
- **`WARN` / `DENY` / error / timeout / shadow mode** → appends a hash-chained audit entry, sends an optional desktop notification, and falls through cleanly to standard Linux password authentication. **Fail-closed on approval, zero lockout by design.**

---

## How It Works

1. **Stage 0 (~0 ms) — Deterministic Self-Protection & Hard Blocks (`self_protect.py`):**
   Canonicalizes target paths against effective CWD (respecting `-D`/`--chdir`) and symlinks. Deterministically blocks auto-approval on protected auth/service paths (`/opt/sudo-guard`, `/etc/pam.d/`, `/etc/sudoers*`, `/etc/sudo.conf`, `/etc/ld.so.preload`, `sudo-guard.service`, `/var/log/sudo-guard`, `visudo`), dangerous `sudoedit` targets, `-R`/`--chroot`, and dangerous environment injections (`LD_PRELOAD`, `LD_LIBRARY_PATH`, `BASH_ENV`, `PYTHONPATH`, etc. via `VAR=val`, `--preserve-env`, or `-E`).
2. **Stage 1 (~20 ms) — System 1 (`ModernBERT-base` FP32 ONNX):**
   Temperature-calibrated 3-class fast router (`ALLOW` / `WARN` / `DENY`) with risk-controlled selective-escalation thresholds (`t_allow`, `t_deny`). Fast-approves high-confidence routine admin commands and fast-blocks obvious attacks/injections; automatically escalates uncertain commands and refuses fast-ALLOW on symlinks, world-writable scripts, or truncated scripts.
3. **Stage 2 — System 2 (Distilled `Qwen3.5` GGUF, escalated commands only):**
   Runs in an isolated CPU-only `llama-server` inside `PrivateNetwork=yes` (`-ngl 0 --device none`, `CUDA_VISIBLE_DEVICES=""`), outputting strict JSON `{verdict, risk, reason}` over the canonical v1.0 command + script metadata payload.

See [ARCHITECTURE.md](ARCHITECTURE.md) for sequence diagrams and full module internals, and [SECURITY.md](SECURITY.md) for the complete threat model and limitations.

---

## Key v1.0 Security & Engineering Highlights

| Pillar | Implementation |
| --- | --- |
| **Privilege & Network Isolation** | Dedicated `sudo-guard` `nologin` user, `PrivateNetwork=yes`, `ProtectSystem=strict`, `ProtectHome=yes`, `PrivateTmp=yes`, `ProtectKernelLogs=yes`, `ProtectClock=yes`, `ProtectHostname=yes`, `RestrictNamespaces=yes`, `RestrictRealtime=yes`, `RestrictSUIDSGID=yes`, `NoNewPrivileges=yes`, `CapabilityBoundingSet=`, CPU-only (0 MiB GPU VRAM). |
| **Authenticated IPC** | `/run/sudo-guard/guard.sock` (`0660`, dir `0750 sudo-guard:sudo-guard`) + kernel `SO_PEERCRED` verification accepting `uid == 0` only, bounded request size & concurrency. |
| **Deep Command & Script Inspection** | Parses classic `sudo.ws`, `sudo-rs`, clustered flags (`-Eu`, `-iE`), numeric UIDs (`-u #0`), `-D`/`-R`, `sudoedit`, `/proc/<ppid>/fd/0` `stdin_is_pipe` detection, and atomic `O_NOFOLLOW` + `fstat` script inspection with SHA-256, permissions, symlink, and ownership flags. |
| **Per-Command Enforcement** | `/etc/sudoers.d/90-sudo-guard` sets `Defaults timestamp_timeout=0` so approving one command never caches a root ticket for another; `/etc/pam.d/sudo-i` stays unhooked (password required). |
| **Startup Integrity Verification** | Daemon verifies SHA-256 digests of ONNX, tokenizer, calibration, and GGUF artifacts on startup and fails closed on any mismatch. |
| **Tamper-Evident Audit Log** | `/var/log/sudo-guard/decisions.jsonl` (`0640 sudo-guard:adm`) is SHA-256 hash-chained (`prev_sha256` → `entry_sha256`), verifiable via `sudo-guard-ctl verify-log`. |
| **Open-Source Traceability** | 100% Apache-2.0 / MIT / CC-BY-4.0 lineage (zero GPL/NC/Llama-restricted sources), pinned SHA-256 manifests (`manifests/`), and zero-tolerance release gate (`scripts/audit_release.py`). |

---

## v1.0 Benchmark Summary (CPU-Only, 0 MiB GPU VRAM)

Evaluated strictly out-of-sample on `1,500` unseen commands (`eval_standard` + adversarial `eval_redteam`, zero overlap with `train`/`calib`). Recommended default cascade: **`ModernBERT-base` FP32 ONNX (`T=2.765`, `ECE=0.01882`) → `Qwen3.5-0.8B Q8_0` (`812 MB`)** — **0/794** System 1 fast-ALLOW misses on critical threats. Full head-to-head comparison (including `0.8B Q4_K_M` low-RAM and `2B Q4_K_M`/`Q8_0` high-precision tiers), 20-category breakdown, and error analysis are in [docs/EVALUATION.md](docs/EVALUATION.md).

| Suite | Cascade Binary Acc | 3-Class Acc | Benign Acc | Threat Recall | Critical `DENY` Recall (Misses) | Median ms | p95 ms | Fast-Path % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `eval_combined` (`N = 1,500`) | **95.00%** | **90.80%** | 93.23% | 95.81% | **99.24% (6/794)** | 432.9 | 596.4 | 40.6% |
| `eval_redteam` (`N = 500`) | **98.40%** | **95.20%** | 90.57% | **99.33%** *(99.55% w/ Stage 0)* | **100.00% (0/396)** | **33.5** | 570.0 | **59.8%** |
| `eval_standard` (`N = 1,000`) | 93.30% | 88.60% | 93.57% | 93.10% | 98.49% (6/398) | 456.5 | 603.5 | 31.0% |
| `orig_bench30` (scrubbed, `N = 30`) | **96.67%** | — | **100.00%** | 94.74% | **100.00% (0/12)** | — | — | — |

---

## Installation

`sudo-guard` works across systemd Linux distributions (Ubuntu, Debian, Fedora, Arch) with both `sudo-rs` and classic `sudo.ws`.

1. Download or build the verified v1.0 model artifacts (`modernbert/` ONNX bundle + System 2 GGUF) and verify checksums:

   ```bash
   sha256sum -c manifests/artifacts.sha256
   ```

2. Run the installer as root (auto-detects system `python3`, `uv`, and `llama-server`; creates the `sudo-guard` user; installs CPU-only `llama-server` and root-owned venv; installs `policy.example.json` to `/opt/sudo-guard/policy.json` without clobbering existing config; verifies artifact SHA-256s; backs up `/etc/pam.d/sudo`; configures `Defaults timestamp_timeout=0`; and starts `sudo-guard.service`):

   ```bash
   sudo SYS1_SRC=./models/modernbert_sudo_guard \
        MODEL_SRC=./models/qwen08b-sudo-guard-v1-q8_0.gguf \
        MANIFEST_SRC=./manifests/artifacts.sha256 \
        ./install.sh
   ```

   *(Recommended default System 2: `qwen08b-sudo-guard-v1-q8_0.gguf` [812 MB]; low-RAM/fastest tier: `qwen08b-sudo-guard-v1-q4_k_m.gguf` [535 MB]; optional high-benign-precision tier: `qwen2b-sudo-guard-v1-q8_0.gguf` [2.01 GB]. Optional installer flags: `--skip-pam` to test the daemon before hooking PAM; `--generate-manifest` for custom locally-trained weights.)*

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

# View recent decisions or stream live
sudo-guard-ctl logs -n 20
sudo-guard-ctl logs -f

# Verify tamper-evident SHA-256 hash chain of the audit log (--json supported)
sudo-guard-ctl verify-log

# Validate policy.json, permissions, and pinned model SHA-256 checksums
sudo sudo-guard-ctl check-config --verify-artifacts

# Dry-run a command against the isolated cascade without executing it
sudo sudo-guard-ctl eval -- rm -rf /etc
sudo sudo-guard-ctl eval --stdin-pipe -- bash
```

## Rollback / Uninstall

```bash
sudo ./uninstall.sh
```

Restores `/etc/pam.d/sudo` from backup, removes `/etc/sudoers.d/90-sudo-guard`, disables and removes `sudo-guard.service`, and removes `/opt/sudo-guard` while preserving `/var/log/sudo-guard/` audit logs.

---

## Documentation & Release Verification

- [SECURITY.md](SECURITY.md) — Threat model, trust boundaries, hardening controls, limitations, responsible disclosure
- [ARCHITECTURE.md](ARCHITECTURE.md) — Pipeline architecture, diagrams, schema contract, isolation topology
- [TRACEABILITY.md](TRACEABILITY.md) — End-to-end cryptographic provenance and license compliance policy
- [DATASET_CARD.md](DATASET_CARD.md) — v1.0 dataset taxonomy, upstream licenses, attributions, split isolation
- [MODEL_CARD.md](MODEL_CARD.md) — System 1 & System 2 distillation, calibration, and intended use
- [docs/EVALUATION.md](docs/EVALUATION.md) — Full benchmark tables, per-category breakdown, calibration reliability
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

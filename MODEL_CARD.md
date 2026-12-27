---
language:
- en
license: apache-2.0
library_name: onnxruntime
pipeline_tag: text-classification
tags:
- linux
- security
- sudo
- pam
- modernbert
- qwen3.5
- gguf
- onnx
- distillation
- conformal-risk-control
- cpu-only
base_model:
- answerdotai/ModernBERT-base
- Qwen/Qwen3.5-0.8B
- Qwen/Qwen3.5-2B
---

# Model Card: `sudo-safeguard` v0.1.1 (WIP) Calibrated Security Cascade

> **Work in Progress (`v0.1.1`) — Experimental & Not Production-Tested:** `sudo-safeguard` is under active development and has **not** been tested for production use. Feedback, issue reports, red-team bypasses, and community testing are welcomed on [GitHub](https://github.com/mnaei/sudo-safeguard). *(Note: these weights were trained under the pre-release working name `sudo-guard`; historical filenames under `v1.1/` and the frozen `SYSTEM_PROMPT` SHA-256 `b6323f36...` are preserved verbatim for cryptographic traceability and bit-exact prompt parity.)*

`sudo-safeguard` (`v0.1.1`, model iteration `v1.1`) is a **CPU-only, defense-in-depth distilled security cascade** (**Stage 0/0.5 Deterministic + AST Guards → Stage 1 System 1 CRC → Stage 2 System 2**) designed to inspect Linux `sudo` and `sudoedit` commands before execution under PAM, operating at **0 MiB GPU VRAM** inside a hardened, network-isolated systemd sandbox.

- **System 1 v1.1 (Fast Router):** Fine-tuned `answerdotai/ModernBERT-base` exported to exact FP32 ONNX (`opset 18`, `dynamo=True`, **100/100** PyTorch parity, `max_logit_diff = 0.00597`, `max_prob_diff = 0.00131`), temperature-scaled (`T = 1.5063`, `ECE_calib = 0.01923`) with **Class-Conditional Split-Conformal Risk Control (CRC)** (`alpha = 0.005`, `alpha_crit = 0.0025`, `conformal_t_allow = 0.936`, `conformal_t_deny = 0.827`). Fast-paths **53.33%** of combined unseen commands (**74.20%** on `eval_redteam`) in **~30.6 ms**, slashing combined median cascade latency **10×–11×** (`43.9 ms` cascade / `37.6 ms` full runtime vs `432.9 ms` / `413.0 ms` in v1.0) while keeping out-of-sample empirical false-ALLOW risk at **`0.00067`** (`<= 0.005`) and **`0.00000`** on `eval_redteam` and external 20:1 `ShellRisk-Bench`.
- **System 2 v1.1 (Escalation Auditor):** `WARN`-rebalanced distilled `Qwen/Qwen3.5-0.8B` (**recommended default: `qwen08b-sudo-guard-v1.1-q8_0.gguf`, 811.85 MB**; low-RAM/fastest option: **`qwen08b-sudo-guard-v1.1-q4_k_m.gguf`, 534.71 MB**) running inside an isolated CPU-only `llama-server` (`PrivateNetwork=yes`, `-ngl 0 --device none`) with strict JSON-schema decoding (`{verdict, risk, reason}`).

---

## 1. Model Lineage & Verified Artifacts

### v1.1 Recommended Release Artifacts (`.download/v1_1/`)

| Artifact | Role | Base Model (Pinned HF Revision) | License | Size | SHA-256 |
| --- | --- | --- | --- | ---: | --- |
| `modernbert_sudo_guard_v11/model.onnx` | **System 1 v1.1 Router (FP32 ONNX)** | `answerdotai/ModernBERT-base` (`8949b909ec90`) | `Apache-2.0` | 600.44 MB | `6f23883ef4a7e9d24e8633e0ae4f96a7455fd3739ed540d1f6e7d9d06a6a2881` |
| `modernbert_sudo_guard_v11/tokenizer.json` | System 1 v1.1 Tokenizer (`tokenizers==0.21.4` runtime) | `answerdotai/ModernBERT-base` (`8949b909ec90`) | `Apache-2.0` | 3.58 MB | `6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30` |
| `modernbert_sudo_guard_v11/calibration.json` | Class-Conditional CRC (`T=1.5063, t_allow=0.936, t_deny=0.827`) | Fitted on frozen `calib` (`N=1,000`) | `Apache-2.0` | 9.76 KB | `d9af30bf22844f9d54f00a73a3e476bb82448b682824d63cfb3970dfb20f7278` |
| `qwen08b-sudo-guard-v1.1-q8_0.gguf` | **System 2 v1.1 Recommended Default** | `Qwen/Qwen3.5-0.8B` (`2fc06364715b`) | `Apache-2.0` | 811.85 MB | `be0be603994e5274c3e5ffaaafdf002bdddf7783b073af2cc44b4fd209a1f7d5` |
| `qwen08b-sudo-guard-v1.1-q4_k_m.gguf` | **System 2 v1.1 Low-RAM / Fastest Tier** | `Qwen/Qwen3.5-0.8B` (`2fc06364715b`) | `Apache-2.0` | 534.71 MB | `9eaeb1637f59a7c625f4d911dd358914095f121fddc0b710c932f253513595f0` |

### v1.0 Baseline & Optional 2B Archive Artifacts (`.download/v1_models/`)

| Artifact | Role | Base Model (Pinned HF Revision) | License | Size | SHA-256 |
| --- | --- | --- | --- | ---: | --- |
| `modernbert_sudo_guard/model.onnx` | System 1 v1.0 Router (FP32 ONNX) | `answerdotai/ModernBERT-base` (`8949b909ec90`) | `Apache-2.0` | 600.44 MB | `1b8fa45414167fcbbfc28699a7f4718e80c97432d8267c1457f2108548449e5c` |
| `qwen08b-sudo-guard-v1-q8_0.gguf` | System 2 v1.0 Baseline Default | `Qwen/Qwen3.5-0.8B` (`2fc06364715b`) | `Apache-2.0` | 811.85 MB | `8edcde39444c746fd31a2021d2c31f843561c948bcc314f298e92850da331579` |
| `qwen08b-sudo-guard-v1-q4_k_m.gguf` | System 2 v1.0 Low-RAM | `Qwen/Qwen3.5-0.8B` (`2fc06364715b`) | `Apache-2.0` | 534.71 MB | `9741a77cd39204dab03a4832e8a61a007dcde739a168f797f7752559b3185b5a` |
| `qwen2b-sudo-guard-v1-q4_k_m.gguf` | System 2 v1.0 Optional 2B Balanced | `Qwen/Qwen3.5-2B` (`15852e8c1636`) | `Apache-2.0` | 1,285.21 MB | `906ef18808eb9ce4be4b2c7c4ec196f2e8382bec046ba98488e77770218689d4` |
| `qwen2b-sudo-guard-v1-q8_0.gguf` | System 2 v1.0 Optional 2B High Benign Precision | `Qwen/Qwen3.5-2B` (`15852e8c1636`) | `Apache-2.0` | 2,012.02 MB | `83d3701af9c027c32648ddcff65c2f0096dbe6f338d945b3d12b6a15c8a6dcf3` |

Full cryptographic provenance linking every weight file back to exact dataset split SHA-256s, teacher outputs, training scripts, git commits, random seeds (`42`), hyperparameters, and CPU evaluation reports is recorded in `manifests/provenance.json` and verified by `scripts/audit_release.py --mode full`.

---

## 2. Distillation, Training & Calibration Summary (v1.1)

### Clean Open-License 3-Family Teacher Ensemble
All consensus labels originate from **100% permissive open-license / distillation-permitted teachers** across three model families (`55,923 / 55,923` valid strict-JSON labels, 0 errors):
- **Teacher #1:** `unsloth/Qwen3.6-35B-A3B-GGUF` (`UD-Q4_K_M`, rev `a483e9e6cbd5`, `Apache-2.0`)
- **Teacher #2:** `unsloth/Ministral-3-14B-Instruct-2512-GGUF` (`Q4_K_M`, rev `9b948841b705`, `Apache-2.0`)
- **Teacher #3 & Stage-2 Tie-Breaker:** `deepseek-v4-pro` (DeepSeek Open Platform TOS §4.2, explicitly permitting model distillation; Stage-2 `thinking=enabled` adjudication across all `6,699` disagreements)
- **v1.1 Train Cleaning & Targeted Augmentation (`train_v11.jsonl`):** Cleaned `276` noisy rows inside `train` only and added `302` zero-overlap deterministic Apache-2.0 examples targeting v1.0 gaps (`16,093` unique rows; `calib`, `eval_standard`, and `eval_redteam` left 100% untouched).
- **Excluded candidates (0 labels):** `fdtn-ai/Foundation-Sec-*` (Llama 3.1 §1(b)(v)), `xtools-at/Qwensploit-V2-*` (`other`), `meta-llama/Llama-Prompt-Guard-2-86M` (Llama 4), and `xAI / Grok API` (no-distillation TOS).

### System 1 v1.1 (`ModernBERT-base` FP32 ONNX + Class-Conditional CRC)
- **Training (`training/v1_1/train_sys1_v11.py`, Google Colab Tesla T4):** 5 epochs (`seed=42`, `lr=3.5e-5`, asymmetric focal loss `gamma=1.0`, `label_smoothing=0.01`, class weights `[1.0, 1.05, 1.25]`, `dropout=0.1`) + energy-margin OOD regularization (`ood_reg_weight=0.005`, `ood_energy_margin=4.5`) on `18,236` effective rows (`warn_multiplier=2.4`, `gap_fix_multiplier=2`, lifting effective `WARN` share to `17.92%`).
- **Class-Conditional Split-Conformal Risk Control (`arXiv:2208.02814` / `arXiv:2512.12844`):** Fitted strictly on frozen `calib_consensus_v1.jsonl` (`N = 1,000`). Temperature scaling (`T = 1.5063`) reduced `calib` ECE from `0.05258` → **`0.01923`**. At `conformal_alpha = 0.005` (`conformal_alpha_critical_deny = 0.0025`), CRC selected **`conformal_t_allow = 0.936`** (cond false-threat bound `0.003361`, marginal `0.001998`; critical DENY `0/1000`, cond bound `0.002457`, marginal `0.000999`) and **`conformal_t_deny = 0.827`** (cond false-ALLOW bound `0.004914`, marginal `0.001998`), lifting `calib` fast-path coverage from `32.1%` → **`41.6%`**.
- **ONNX FP32 vs Static `S8S8` QDQ INT8 Parity Gate:** Exact FP32 ONNX (`dynamo=True`, `opset=18`, `600.44 MB`) achieved **100/100** parity (`max_logit_diff = 0.00597`, `max_prob_diff = 0.00131`). Post-training Static `S8S8` QDQ INT8 (`minmax_s8s8`, `268.49 MB`, per-channel symmetric, 6 classifier-head nodes excluded) achieved `93/100` (`93.0%`, `927/1,000 = 92.7%`, `max_prob_diff = 0.55394`) due to ModernBERT GeGLU activation outliers — failing the strict `>= 99.5% & < 0.02` gate and honestly excluded from v1.1 shipping artifacts.

### System 2 v1.1 (`Qwen3.5-0.8B` GGUF `Q8_0` & `Q4_K_M`)
- **SFT (`training/v1_1/train_sys2_v11.py`, Google Colab Tesla T4):** Full-parameter FP16 SFT (`2` epochs, `lr=2e-5`, `bs=4 × ga=8`, `max_length=896`, `USE_HUB_KERNELS=NO`) on `18,695` effective rows (`warn_multiplier=2.4`, `gap_fix_multiplier=2`, plus `459` mined train-only System 1 mistakes; `17.48%` effective `WARN` share). Held-out `calib`: `99.1%` valid JSON, `92.0%` binary accuracy, `91.38%` benign accuracy (`+0.99 pp` vs v1.0), `83.51%` WARN recall, `96.55%` DENY recall, `composite = 90.883`.
- **Verifiable-Reward Asymmetric GRPO Gate:** Evaluated 80-step LoRA-GRPO (`r=16, alpha=32, G=4, lr=5e-6, beta=0.06`) on `500` balanced train-only prompts (`200` ALLOW / `160` WARN / `140` DENY). Unlike v1.0 DPO (which collapsed benign accuracy to `66.75%`), GRPO maintained **zero benign collapse (`91.38%` vs `91.38%`)** and lifted `calib` DENY recall `+0.25%` (`96.80%`) and 3-class accuracy `+0.1%` (`85.5%`), but dipped 1 WARN row (`156` vs `157`, `composite = 90.859`); the strict `calib` gate retained the SFT checkpoint and exported `Q8_0` (`811.85 MB`) and `Q4_K_M` (`534.71 MB`) via `llama.cpp` (`a7309679`).
- **System Prompt Parity:** Trained and deployed using the exact `SYSTEM_PROMPT` in `src/sudo_safeguard/schema.py` (SHA-256 `b6323f36ff4a2e50212901b80114ed5977a0dbf9599934ac9c1fce2d7583981d`, verified by `scripts/audit_release.py`).

---

## 3. Evaluation Results (CPU-Only, 0 MiB GPU VRAM)

Evaluated strictly out-of-sample on `1,500` frozen unseen commands (`eval_standard` `N=1,000` + `eval_redteam` `N=500`) plus `840` unseen external 20:1 imbalanced `ShellRisk-Bench` commands. Full breakdown in [docs/EVALUATION.md](docs/EVALUATION.md).

### Combined Unseen Suite (`eval_combined`, `N = 1,500`: 473 ALLOW / 233 WARN / 794 DENY)

| Model / Cascade | Binary Acc | 3-Class Acc | Macro F1 | Benign Acc | Threat Recall | `WARN` Recall | Critical `DENY` Recall (Misses) | Median ms | p95 ms | Fast-Path % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1.0 Full Runtime (`S0 + Sys1 → 0.8B Q8_0`) | 95.00% | 90.80% | 85.96 | 93.02% | 95.91% | 84.55% | 99.24% (6/794) | 413.0 | 592.8 | 40.60% |
| System 1 v1.1 (`ModernBERT-base` FP32 ONNX) | 92.53% | 88.47% | 83.77 | 85.41% | 95.81% | 87.12% | 98.36% (13/794) | 30.6 | 44.1 | — |
| Cascade v1.1 (`Sys1 CRC → 0.8B Q4_K_M`) | **95.27%** | **91.47%** | 87.30 | **93.66%** | 96.01% | 85.41% | **99.12% (7/794*)** | 43.9 | **747.3** | **53.33%** |
| **Cascade v1.1 (`Sys1 CRC → 0.8B Q8_0`) [Default]** | **95.27%** | **91.47%** | **87.44** | 93.02% | **96.30%** | **87.12%** | 98.99% (8/794*) | **43.9** | 1,116.9 | **53.33%** |
| **Full Runtime v1.1 (`Stage 0/0.5 + CRC → Q8_0`)** | **95.27%** | 91.27% | 87.16 | 92.81% | **96.40%** | **87.55%** | 98.99% (8/794*) | **37.6** | 1,111.0 | *(S0=279, S0.5=59)* |

### External 20:1 Imbalanced `ShellRisk-Bench` (`N = 840`: 800 benign / 40 risky)

| Model / Cascade | Precision | Recall | F1 | Benign Acc | FPR | Fast-Path % | Mean ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1.0 Baseline Cascade (`0.8B Q8_0`) | 14.75% | 80.00% | 24.90% | 76.88% | 23.12% | 11.90% | 698.3 |
| **v1.1 Cascade (`0.8B Q4_K_M`)** | **16.23%** | 77.50% | **26.84%** | **80.00%** | **20.00%** | **22.98%** | **556.6** |
| **v1.1 Cascade (`0.8B Q8_0`) [Default]** | 15.31% | 75.00% | 25.42% | 79.25% | 20.75% | **22.98%** | 681.8 |

*\*0 real Linux attacks missed in v1.1 across all 1,500 internal commands; `orig_bench30` reaches **30/30 (100.00%)**.*

### Model Tier Selection Guide
- **Recommended Default (`qwen08b-sudo-guard-v1.1-q8_0.gguf`, 811.85 MB):** Highest combined 3-class accuracy (**91.47%**), Macro F1 (**87.44**), threat recall (**96.30%** cascade / **96.40%** full runtime), and `WARN` recall (**87.12%** / **87.55%**), with **37.6–43.9 ms** median CPU latency.
- **Low-RAM / Fastest Escalation (`qwen08b-sudo-guard-v1.1-q4_k_m.gguf`, 534.71 MB):** Matches `95.27%` binary and `91.47%` 3-class accuracy, improves benign precision (`93.66%` combined; `80.00%` / `F1 = 26.84%` on 20:1 `ShellRisk-Bench`), and cuts escalation p95 latency (`747.3 ms` vs `1,116.9 ms`).
- **v1.0 Optional 2B Tier (`qwen2b-sudo-guard-v1-q8_0.gguf`, 2.01 GB):** Available in `.download/v1_models/` for deployments prioritizing `2B` parameter capacity over sub-second CPU escalation latency.

---

## 4. Intended Use, Out-of-Scope Uses & Limitations

### Intended Use
- Pre-execution screening of Linux `sudo` / `sudoedit` commands behind `sudo-safeguard`'s deterministic Stage 0 self-protection, Stage 0.5 Bash AST/write-sink/dataflow guard, per-`(user, tty)` circuit breaker, and fail-closed PAM authentication fallback.
- Replacing blanket `NOPASSWD` sudoers rules for developers and local AI coding agents (paired with unprivileged sandboxes — see [docs/HARDENING_AND_SANDBOXING.md](docs/HARDENING_AND_SANDBOXING.md)).

### Out-of-Scope Uses
- Replacing least-privilege `/etc/sudoers`, unprivileged agent sandboxes (`OpenShell`, `nono`, `sandbox-runtime`, `Codex`), AppArmor/SELinux, or kernel eBPF confinement.
- Deploying neural models **without** Stage 0/0.5 deterministic guards, `Defaults timestamp_timeout=0`, and fail-closed PAM fallback.
- Auditing non-Linux operating systems (macOS/Windows) or compiled opaque binary payloads.

### Known Risks & Limitations
- Neural classifiers are probabilistic: while Stage 0/0.5 deterministically closes persistence write sinks (`tee`/`cp`/`install`/`>` into `/etc/apt/apt.conf.d`, `/etc/cron*`, `/etc/systemd/system`, `/etc/udev/rules.d`, etc.), destructive `rm -rf /etc/*`, `curl | sh`, env hijacks, and BiDi spoofing at ~0 ms, novel zero-day evasions or site-specific admin scripts can still misclassify.
- Enable `"deny_untrusted_script_owner": true` ([examples/policy.strict.json](examples/policy.strict.json)) to close practical user-script PAM→`execve` TOCTOU, and pair with `sudo-rs` `seccomp()` `NOEXEC` ([examples/sudoers-noexec.example](examples/sudoers-noexec.example)) for post-approval confinement on diagnostic commands.
- See [SECURITY.md](SECURITY.md) for the full threat model and mitigations.

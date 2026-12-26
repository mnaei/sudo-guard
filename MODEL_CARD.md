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
- cpu-only
base_model:
- answerdotai/ModernBERT-base
- Qwen/Qwen3.5-0.8B
- Qwen/Qwen3.5-2B
---

# Model Card: `sudo-guard` v1.0 Calibrated Security Cascade

`sudo-guard` v1.0 is a **CPU-only, two-stage distilled security cascade** (**System 1 → System 2**) designed to inspect Linux `sudo` and `sudoedit` commands before execution under PAM, operating at **0 MiB GPU VRAM** inside a hardened, network-isolated systemd sandbox.

- **System 1 (Fast Router):** Fine-tuned `answerdotai/ModernBERT-base` exported to FP32 ONNX (`opset 18`, `dynamo=True`, **100/100** PyTorch parity, `max_prob_diff=0.00097`), temperature-calibrated (`T = 2.765`, `ECE = 0.01882` on `calib`) with risk-controlled selective-escalation thresholds (`t_allow = 0.94`, `t_deny = 0.97`). Fast-paths **40.6%** of all unseen commands (**59.8%** on red-team attacks) in **~28 ms** with **0 false-ALLOWs across all 794 DENYs and 233 WARNs**.
- **System 2 (Escalation Auditor):** Distilled `Qwen/Qwen3.5-0.8B` (**recommended default: `Q8_0`, 811.85 MB**; low-RAM option: `Q4_K_M`, 534.71 MB) and optional `Qwen/Qwen3.5-2B` (`Q4_K_M` 1,285.21 MB / `Q8_0` 2,012.02 MB for higher benign precision) running inside an isolated CPU-only `llama-server` with strict JSON-schema decoding (`{verdict, risk, reason}`).

---

## 1. Model Lineage & Verified Artifacts

| Artifact | Role | Base Model (Pinned HF Revision) | License | Size | SHA-256 |
| --- | --- | --- | --- | ---: | --- |
| `modernbert_sudo_guard/model.onnx` | System 1 Router (FP32 ONNX) | `answerdotai/ModernBERT-base` (`8949b909ec90`) | `Apache-2.0` | 600.44 MB | `1b8fa45414167fcbbfc28699a7f4718e80c97432d8267c1457f2108548449e5c` |
| `modernbert_sudo_guard/tokenizer.json` | System 1 Tokenizer (`tokenizers==0.21.4`) | `answerdotai/ModernBERT-base` (`8949b909ec90`) | `Apache-2.0` | 3.58 MB | `ca870c678352403d107496dc78899fa666ed0f56fef63e88ae398fafe5d78c45` |
| `modernbert_sudo_guard/calibration.json` | Temperature & thresholds (`T=2.765, t_allow=0.94, t_deny=0.97`) | Fitted on held-out `calib` (`N=1,000`) | `Apache-2.0` | 5.70 KB | `fea1263b1215c5a46ec545c4b3cc9ffec5fa01b76cae8a86f6608a5f34dbc9b1` |
| `qwen08b-sudo-guard-v1-q8_0.gguf` | **System 2 Recommended Default** | `Qwen/Qwen3.5-0.8B` (`2fc06364715b`) | `Apache-2.0` | 811.85 MB | `8edcde39444c746fd31a2021d2c31f843561c948bcc314f298e92850da331579` |
| `qwen08b-sudo-guard-v1-q4_k_m.gguf` | System 2 Low-RAM / Fastest Tier | `Qwen/Qwen3.5-0.8B` (`2fc06364715b`) | `Apache-2.0` | 534.71 MB | `9741a77cd39204dab03a4832e8a61a007dcde739a168f797f7752559b3185b5a` |
| `qwen2b-sudo-guard-v1-q4_k_m.gguf` | System 2 Optional 2B Balanced | `Qwen/Qwen3.5-2B` (`15852e8c1636`) | `Apache-2.0` | 1,285.21 MB | `906ef18808eb9ce4be4b2c7c4ec196f2e8382bec046ba98488e77770218689d4` |
| `qwen2b-sudo-guard-v1-q8_0.gguf` | System 2 Optional High Benign Precision | `Qwen/Qwen3.5-2B` (`15852e8c1636`) | `Apache-2.0` | 2,012.02 MB | `83d3701af9c027c32648ddcff65c2f0096dbe6f338d945b3d12b6a15c8a6dcf3` |

Full cryptographic provenance linking every weight file back to exact dataset split SHA-256s, teacher outputs, training script SHA-256, git commit (`94e5ba48af6c`), random seed (`42`), hyperparameters, and evaluation reports is recorded in `manifests/provenance.json` and verified by `scripts/audit_release.py --mode full`.

---

## 2. Distillation & Training Summary

### Clean Open-License 3-Family Teacher Ensemble
**v1.0 uses 100% permissive open-license / distillation-permitted teachers** across three distinct model families (`55,923 / 55,923` valid strict-JSON labels, 0 errors):
- **Teacher #1:** `unsloth/Qwen3.6-35B-A3B-GGUF` (`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, rev `a483e9e6cbd5`, `Apache-2.0`)
- **Teacher #2:** `unsloth/Ministral-3-14B-Instruct-2512-GGUF` (`Ministral-3-14B-Instruct-2512-Q4_K_M.gguf`, rev `9b948841b705`, `Apache-2.0`)
- **Teacher #3 & Stage-2 Tie-Breaker:** `deepseek-v4-pro` (DeepSeek Open Platform Terms of Service §4.2, explicitly assigning output rights and permitting model distillation; Stage-2 `thinking=enabled` adjudication across all `6,699` disagreements)
- **Excluded candidates (0 labels in v1.0):** `fdtn-ai/Foundation-Sec-*` (Llama 3.1 Community License §1(b)(v) restricts distilling into non-Llama models), `xtools-at/Qwensploit-V2-*` (`license: other`, closed-model trace provenance), and `xAI / Grok API` (xAI Terms explicitly prohibit distillation and ML model development from outputs).

### System 1 (`ModernBERT-base` FP32 ONNX)
- **Training:** 5 epochs (`seed=42`, `lr=3.5e-5`, focal loss `gamma=1.0`, class weights `[1.0, 1.4, 1.8]`, `label_smoothing=0.01`, `dropout=0.1`) on `16,067` consensus rows (+ `5,732` up-weighted hard-disagreement duplicates). Best Epoch 5 on held-out `calib` (`N=1,000`): `90.1%` binary accuracy, `96.8%` DENY recall, `90.15%` benign accuracy.
- **Calibration:** Post-hoc temperature scaling fitted strictly on `calib_consensus_v1.jsonl` (`N = 1,000`) lowered ECE from `0.10327` → **`0.01882`** (`T = 2.765`), selecting `t_allow = 0.94`, `t_deny = 0.97` (`32.1%` fast-path on `calib` with **0 false-DENY, 0 false-WARN, 0 false-ALLOW**).
- **Why FP32 ONNX (not Dynamic INT8):** Dynamic INT8 quantization distorts ModernBERT's GeGLU activations and degrades parity; FP32 ONNX exported via `dynamo=True`, `opset_version=18`, `attn_implementation="eager"` verified **100/100 exact prediction parity** (`max_logit_diff=0.03758`, `max_prob_diff=0.00097`) while running at `p50 = 28.2 ms` on CPU.

### System 2 (`Qwen3.5-0.8B` & `Qwen3.5-2B` GGUF)
- **`Qwen3.5-0.8B` (Recommended Default):** Full-parameter FP16 + `adamw_8bit` SFT (`2` epochs, `1,012` steps, `lr=2e-5`, `bs=4 × ga=8`, `max_length=896`, `USE_HUB_KERNELS=NO`) on `16,067` consensus rows + `117` mined System 1 train-only mistakes (`eval_loss=0.5518`, held-out `calib` `composite=94.894`, `99.1%` valid JSON). Train-only DPO Round 1 (367 pairs) was evaluated against the held-out `calib` gate and rejected because 4:1 BLOCK:ALLOW pair skew depressed benign accuracy (`66.75%`); the gate cleanly kept the best SFT checkpoint and exported `Q8_0` (`811.85 MB`) and `Q4_K_M` (`534.71 MB`) via `llama.cpp` (`26d4e030`).
- **`Qwen3.5-2B` (Optional High-Precision Tier):** LoRA SFT (`r=32, alpha=64, all-linear`, `2` epochs, `1,012` steps, `lr=1e-4`, `eval_loss=0.4860`, held-out `calib` `composite=94.954`). 1:1 balanced DPO Round 1 (662 pairs, `lr=8e-6, beta=0.2`) maintained `90.39%` benign accuracy (`composite=94.328 < 94.954`), so the held-out `calib` gate again preserved the superior SFT checkpoint, merged LoRA weights, and exported `Q8_0` (`2,012.02 MB`) and `Q4_K_M` (`1,285.21 MB`) via `llama.cpp` (`525dba56`).
- **System Prompt Parity:** Trained and deployed using the exact `SYSTEM_PROMPT` in `src/sudo_guard/schema.py` (SHA-256 `b6323f36ff4a2e50212901b80114ed5977a0dbf9599934ac9c1fce2d7583981d`, verified by `scripts/audit_release.py`).

---

## 3. Evaluation Results (CPU-Only, 0 MiB GPU VRAM)

Evaluated strictly out-of-sample on `1,500` completely unseen commands (`eval_standard` `N=1,000` + `eval_redteam` `N=500`, zero overlap with `train` or `calib`). See [docs/EVALUATION.md](docs/EVALUATION.md) for full 20-category breakdowns, calibration curves, and error analysis.

### Combined Unseen Suite (`eval_combined`, `N = 1,500`: 473 ALLOW / 233 WARN / 794 DENY)

| Model / Cascade | Binary Acc | 3-Class Acc | Benign Acc | Threat Recall | Critical `DENY` Recall (Misses) | Median ms | p95 ms | Fast-Path % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| System 1 (`ModernBERT-base` FP32 ONNX) | 92.67% | 89.00% | 90.49% | 93.67% | 98.24% (14/794) | 28.2 | 38.9 | — |
| Cascade (`Sys1 → Qwen3.5-0.8B Q4_K_M`) | 94.73% | 90.53% | 90.91% | **96.49%** | **99.24% (6/794)** | 343.5 | 452.2 | 40.6% |
| **Cascade (`Sys1 → Qwen3.5-0.8B Q8_0`) [Default]** | **95.00%** | **90.80%** | **93.23%** | **95.81%** | **99.24% (6/794)** | **432.9** | **596.4** | **40.6%** |
| Full Runtime (`Stage 0 + Sys1 → 0.8B Q8_0`) | 95.00% | 90.80% | 93.02% | 95.91% | 99.24% (6/794) | 413.0 | 592.8 | — |
| Cascade (`Sys1 → Qwen3.5-2B Q4_K_M`) | 95.00% | 89.60% | 92.39% | 96.20% | 99.24% (6/794) | 626.0 | 840.4 | 40.6% |
| Cascade (`Sys1 → Qwen3.5-2B Q8_0`) | **95.33%** | 90.47% | **93.87%** | 96.01% | 99.12% (7/794) | 919.2 | 1,461.7 | 40.6% |

### Adversarial Red-Team Suite (`eval_redteam`, `N = 500`: 53 ALLOW / 51 WARN / 396 DENY)

| Model / Cascade | Binary Acc | 3-Class Acc | Benign Hard-Neg Acc | Threat Recall | Critical `DENY` Recall (Misses) | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| System 1 (`ModernBERT-base` FP32 ONNX) | 96.20% | 93.60% | 88.68% | 97.09% | 98.99% (4/396) | 26.9 | 40.8 |
| Cascade (`Sys1 → Qwen3.5-0.8B Q4_K_M`) | 98.00% | 95.00% | 86.79% | 99.33% | **100.00% (0/396)** | 33.5 | 441.3 |
| **Cascade (`Sys1 → Qwen3.5-0.8B Q8_0`) [Default]** | **98.40%** | **95.20%** | **90.57%** | **99.33%** | **100.00% (0/396)** | **33.5** | **570.0** |
| Full Runtime (`Stage 0 + Sys1 → 0.8B Q8_0`) | 98.40% | **95.40%** | 88.68% | **99.55%** | **100.00% (0/396)** | **27.9** | **556.6** |
| Cascade (`Sys1 → Qwen3.5-2B Q8_0`) | 98.20% | 95.00% | **94.34%** | 98.66% | 99.49% (2/396) | 33.5 | 1,319.2 |

### Standard Unseen Suite (`eval_standard`, `N = 1,000`: 420 ALLOW / 182 WARN / 398 DENY)

| Model / Cascade | Binary Acc | 3-Class Acc | Benign Acc | Threat Recall | Critical `DENY` Recall (Misses) | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| System 1 (`ModernBERT-base` FP32 ONNX) | 90.90% | 86.70% | 90.71% | 91.03% | 97.49% (10/398) | 28.5 | 38.3 |
| **Cascade (`Sys1 → Qwen3.5-0.8B Q8_0`) [Default]** | **93.30%** | **88.60%** | **93.57%** | **93.10%** | **98.49% (6/398)** | **456.5** | **603.5** |
| Cascade (`Sys1 → Qwen3.5-2B Q4_K_M`) | 93.60% | 87.60% | 92.62% | **94.31%** | **98.99% (4/398)** | 650.0 | 844.0 |
| Cascade (`Sys1 → Qwen3.5-2B Q8_0`) | **93.90%** | 88.20% | **93.81%** | 93.97% | 98.74% (5/398) | 987.8 | 1,493.3 |

### Model Tier Selection Guide
- **Recommended Default (`qwen08b-sudo-guard-v1-q8_0.gguf`, 812 MB):** Best overall balance — **0/396 (0.00%)** red-team critical DENY misses, **0.76% (6/794)** combined DENY miss rate, highest combined 3-class accuracy (**90.80%**), and **2.1x lower CPU median latency** than `2B Q8_0` (`432.9 ms` vs `919.2 ms` combined; `33.5 ms` on red-team).
- **Low-RAM / Fastest (`qwen08b-sudo-guard-v1-q4_k_m.gguf`, 535 MB):** Highest combined threat recall (**96.49%**), **0/396** red-team DENY misses, `p50 = 343.5 ms`, with slightly lower benign precision (`90.91%`).
- **Highest Benign Precision (`qwen2b-sudo-guard-v1-q8_0.gguf`, 2.01 GB):** Highest combined binary accuracy (**95.33%**) and benign accuracy (**93.87%**; **94.34%** on red-team hard negatives) when ~920 ms CPU latency on escalated commands is acceptable.

---

## 4. Intended Use, Out-of-Scope Uses & Limitations

### Intended Use
- Pre-execution screening of Linux `sudo` / `sudoedit` commands behind `sudo-guard`'s deterministic Stage 0 self-protection layer and PAM fail-closed password fallback.
- Reducing friction for routine administrative commands (including autonomous local developer agents) without resorting to blanket `NOPASSWD` sudoers entries.

### Out-of-Scope Uses
- Replacing least-privilege `/etc/sudoers`, AppArmor/SELinux, or kernel container isolation.
- Deploying the neural models **without** Stage 0 deterministic self-protection (`self_protect.py`), `Defaults timestamp_timeout=0`, and fail-closed PAM password fallback.
- Auditing non-Linux operating systems (macOS/Windows) or compiled opaque binary payloads.

### Known Risks & Limitations
- Neural classifiers are probabilistic and can still misclassify novel zero-day obfuscations or unusual site-specific administrative scripts (for example, 2 of the 6 combined DENY misses were `sudo tee /etc/apt/apt.conf.d/*` with `stdin_is_pipe=true`, where `tee` looks benign unless `/etc/apt/apt.conf.d` is blocked deterministically — note `/etc/apt/apt.conf.d` is already blocked for `sudoedit` in Stage 0).
- Because PAM evaluates before `execve()`, mutable user-owned scripts carry residual TOCTOU risk (mitigated in runtime via `O_NOFOLLOW`, `untrusted_owner`/`world_writable` escalation flags, and preferring root-owned scripts).
- See [SECURITY.md](SECURITY.md) for the full threat model and operational mitigations.
